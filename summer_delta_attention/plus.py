"""SDA+ : an opt-in, compressed-archive variant of the SDA reference (NumPy only).

This module does not change :mod:`summer_delta_attention.reference`. It keeps the
same no-decay delta-rule fast state and bounded reservoir archive, and adds four
independent, individually switchable pieces:

* **Quantized archive** (``bits``): keys and values are stored as signed integer
  codes with one floating-point scale per vector. Original normalized keys
  are retained by default for reliable overwrite identity. An opt-in
  approximate 64-bit fingerprint mode uses much less identity metadata.
  Both modes count identity storage in the payload. For ``bits < 8`` the codes are held in an int8 array for
  simplicity; ``bytes_of_state_and_archive`` accounts them as *packed* bits.
* **Clustered read** (``probe``, ``n_clusters``): archived keys are grouped by
  spherical k-means and a query scans only the ``probe`` nearest clusters.
  The index is rebuilt lazily after writes. With ``probe >= n_clusters`` the read
  is an exact scan of the archive.
* **Soft confidence gate** (``gate_temperature``): instead of a hard accept/reject
  at ``threshold``, the archive answer and the fast-state answer are blended with
  ``sigmoid((top_similarity - threshold) / gate_temperature)``.
* **Top-m softmax correction** (``top_m``): the archive answer is a softmax mixture
  of the ``top_m`` most similar archived values instead of the single nearest one.

Honest scope note
-----------------
In the equal-logical-payload synthetic benchmark
(``research/plus_equal_memory.py``) capacity differs across methods.
Setting ``use_state=False`` and ``gated=False`` gives a plain quantized, clustered
KV-archive baseline. The benchmark does not isolate an advantage due to the
delta state or gate. The packed payload is not allocated NumPy memory.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .reference import _matching_unit_slot, _finite_delta_update, _scaled_read, _integer_dimension


def _qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


class SummerDeltaAttentionPlus:
    """Delta-rule fast state plus a quantized, clustered, softly gated KV archive.

    Parameters
    ----------
    key_dim, value_dim: Positive vector dimensions.
    capacity: Maximum number of archived KV pairs (0 is permitted). Use
        :meth:`capacity_for_budget` to derive it from a byte budget.
    bits: Archive code width in ``2..8``, or ``None`` for unquantized storage in
        ``dtype``.
    beta: Delta update step in (0, 1].
    threshold: Similarity at which the soft gate is 0.5.
    gate_temperature: Sigmoid temperature; ``0`` gives a hard gate.
    gated: If ``False`` the archive answer is always used (no fast-state blend).
    use_state: If ``False`` the delta state is not maintained (stays zero).
    top_m: Number of nearest archived entries mixed by softmax.
    probe: Number of clusters scanned per read.
    n_clusters: Cluster count; default ``int(sqrt(archive_size))``.
    softmax_scale: Inverse temperature of the top-m softmax.
    seed: Seed for reservoir sampling and k-means initialisation.
    dtype: Floating type of the fast state and of dequantized values.
    overwrite_tol: Stable cosine-deficit tolerance on original keys (latest wins).
        Only the default is accepted in compact mode, which has discrete identity.
    exact_identity: True (default) retains original normalized keys and uses
        the continuous overwrite tolerance. False with quantized storage uses
        a 64-bit BLAKE2b fingerprint of six-decimal normalized components and
        verifies matching quantized codes. This approximate mode can miss
        rewrites at rounding/quantization boundaries and cannot guarantee
        collision-free matching. For bits=None, keys are already retained
        exactly and this flag must remain True.
    """

    _KMEANS_ITERS = 8
    _MIN_INDEXED = 64  # below this many archived pairs an exact scan is used

    def __init__(self, key_dim: int, value_dim: int, *, capacity: int = 32,
                 bits: int | None = 8, beta: float = 0.05, threshold: float = 0.5,
                 gate_temperature: float = 0.05, gated: bool = True,
                 use_state: bool = True, top_m: int = 8, probe: int = 4,
                 n_clusters: int | None = None, softmax_scale: float = 32.0,
                 seed: int = 0, dtype=np.float64, overwrite_tol: float = 1e-9,
                 exact_identity: bool = True):
        key_dim = _integer_dimension(key_dim, "key_dim")
        value_dim = _integer_dimension(value_dim, "value_dim")
        capacity = _integer_dimension(capacity, "capacity", 0)
        if bits is not None:
            bits = _integer_dimension(bits, "bits", 2)
            if bits > 8:
                raise ValueError("bits must be None or an integer in 2..8")
        if not (0 < beta <= 1):
            raise ValueError("Require 0 < beta <= 1")
        if not np.isfinite(threshold) or not -1 <= threshold <= 1:
            raise ValueError("threshold must be finite and in [-1, 1]")
        if (not np.isfinite(gate_temperature) or gate_temperature < 0 or
                not np.isfinite(softmax_scale) or softmax_scale <= 0):
            raise ValueError("Require finite gate_temperature >= 0 and softmax_scale > 0")
        top_m = _integer_dimension(top_m, "top_m")
        probe = _integer_dimension(probe, "probe")
        if n_clusters is not None:
            n_clusters = _integer_dimension(n_clusters, "n_clusters")
        self.key_dim, self.value_dim, self.capacity = key_dim, value_dim, capacity
        self.bits, self.beta, self.threshold = bits, beta, threshold
        self.gate_temperature, self.gated, self.use_state = gate_temperature, gated, use_state
        self.top_m, self.probe, self.n_clusters = top_m, probe, n_clusters
        self.softmax_scale = softmax_scale
        self.dtype = np.dtype(dtype)
        if not np.issubdtype(self.dtype, np.floating):
            raise ValueError("dtype must be floating")
        if not (0 <= overwrite_tol < 1):
            raise ValueError("Require 0 <= overwrite_tol < 1")
        self.overwrite_tol = overwrite_tol
        if not isinstance(exact_identity, (bool, np.bool_)):
            raise ValueError("exact_identity must be boolean")
        if not exact_identity and (bits is None or overwrite_tol != 1e-9):
            raise ValueError("compact identity requires quantized bits and default overwrite_tol")
        self.exact_identity = bool(exact_identity)
        self._scale_dtype = np.dtype(np.result_type(self.dtype, np.float32))
        self.state = np.zeros((key_dim, value_dim), dtype=self.dtype)
        code_dtype = np.int8 if bits is not None else self.dtype
        self._kq = np.zeros((capacity, key_dim), dtype=code_dtype)
        self._vq = np.zeros((capacity, value_dim), dtype=code_dtype)
        self._ks = np.ones(capacity if bits is not None else 0, dtype=self._scale_dtype)
        self._vs = np.ones(capacity if bits is not None else 0, dtype=self._scale_dtype)
        # Do not use lossy compressed keys for identity matching: distinct
        # inputs can quantize to identical codes. Count this metadata explicitly.
        self._identity = (self._kq if bits is None else
                          np.zeros((capacity, key_dim), dtype=self.dtype)
                          if self.exact_identity else np.zeros(capacity, dtype=np.uint64))
        self._size = 0
        self._seen = 0
        self._rng = np.random.default_rng(seed)
        self._index_rng_seed = seed
        self._dirty = True
        self._cent: np.ndarray | None = None
        self._members: list[np.ndarray] = []

    # ------------------------------------------------------------------ utils
    def _unit(self, x, dim: int) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        if x.shape != (dim,):
            raise ValueError(f"Expected vector shape {(dim,)}, got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("Vector must be finite")
        peak = np.max(np.abs(x))
        if peak == 0:
            raise ValueError("Vector must have nonzero norm")
        calc = np.result_type(self.dtype, np.float32)
        x = x.astype(calc) / calc.type(peak)
        norm = np.linalg.norm(x)
        if not np.isfinite(norm) or not norm > 0:
            raise ValueError("Vector norm cannot be represented")
        return (x / norm).astype(self.dtype)

    def _encode(self, x: np.ndarray):
        if self.bits is None:
            return x.astype(self.dtype, copy=True), None
        qmax = _qmax(self.bits)
        calc = np.result_type(self.dtype, np.float64)
        x = x.astype(calc)
        peak = np.max(np.abs(x))
        scale_type = self._scale_dtype.type
        if peak == 0:
            return np.zeros_like(x, dtype=np.int8), scale_type(1)
        # Use at least FP32 scales, including subnormals. Round down at the
        # extreme upper boundary to keep dequantized codes finite.
        tiny = np.nextafter(scale_type(0), scale_type(1))
        raw = peak / qmax
        scale = scale_type(max(raw, tiny))
        if not np.isfinite(scale):
            raise ValueError("Value exceeds quantization scale range")
        limit = np.finfo(self.dtype).max / calc.type(qmax)
        if scale >= limit:
            # A division rounded to the last representable number can still
            # overflow when multiplied back by qmax.
            scale = np.nextafter(scale, scale_type(0))
        if not scale > 0:
            raise ValueError("Value exceeds quantization scale range")
        codes = np.clip(np.rint(x / scale), -qmax, qmax).astype(np.int8)
        return codes, scale

    def _decode(self, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
        if self.bits is None:
            return codes.astype(self.dtype)
        return (codes.astype(self._scale_dtype) * scales[..., None]).astype(self.dtype)

    def _decode_keys(self, idx) -> np.ndarray:
        z = self._decode(self._kq[idx], self._ks[idx] if self.bits is not None else self._ks)
        # Normalization also removes the residual scale rounding error. A
        # quantized direction need not match the original direction exactly.
        calc = np.result_type(self.dtype, np.float32)
        z = z.astype(calc)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("Decoded key norm must be finite and nonzero")
        return (z / norms).astype(self.dtype)

    @staticmethod
    def _fingerprint(key: np.ndarray) -> np.uint64:
        # Quantize the original normalized direction, not the archive codes.
        # Little-endian signed integers canonicalize +/-0 and byte order.
        # Compute fingerprint from the input in FP64, independently of the
        # archive/state dtype; normalizing in FP32 amplifies scale roundoff
        # at hash bin boundaries. Input validity is checked by write().
        raw = np.asarray(key)
        calc = np.result_type(raw.dtype, np.float64) if np.issubdtype(raw.dtype, np.floating) else np.float64
        key = np.asarray(key, dtype=calc)
        peak = np.max(np.abs(key))
        if not np.isfinite(key).all() or not peak > 0:
            raise ValueError("Fingerprint key must be finite and nonzero")
        key = key / peak
        key = key / np.linalg.norm(key)
        canonical = np.rint(key.astype(np.float64) * 1_000_000).astype("<i4")
        digest = hashlib.blake2b(canonical.tobytes(), digest_size=8).digest()
        return np.uint64(int.from_bytes(digest, "little"))

    def _overwrite_slot(self, key, codes, fingerprint):
        if self.exact_identity:
            return _matching_unit_slot(self._identity[:self._size], key, self.overwrite_tol)
        # Scan eight-byte metadata, not a full precision key matrix. No
        # unaccounted Python dictionary. Equal codes are a conservative guard
        # against a fingerprint collision or changed quantization direction.
        for slot in np.flatnonzero(self._identity[:self._size] == fingerprint):
            if np.array_equal(self._kq[slot], codes):
                return int(slot)
        return None

    # ------------------------------------------------------------------ write
    def write(self, key, value) -> None:
        """Process one token: update the fast state and maybe archive the pair."""
        k = self._unit(key, self.key_dim)
        v = np.asarray(value, dtype=self.dtype)
        if v.shape != (self.value_dim,) or not np.isfinite(v).all():
            raise ValueError("Value must be a finite vector of value_dim")
        if self.capacity:
            # Validate/encode/fingerprint before mutating either state or archive.
            fingerprint = None if self.exact_identity else self._fingerprint(key)
            k_code, k_scale = self._encode(k)
            v_code, v_scale = self._encode(v)
            if self.bits is not None:
                norm = np.linalg.norm(k_code.astype(np.float64))
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Encoded key norm must be finite and nonzero")
                k_scale = self._scale_dtype.type(1 / norm)
                if not np.isfinite(self._decode(v_code, np.asarray(v_scale))).all():
                    raise ValueError("Quantized value cannot be decoded finitely")
        if self.use_state:
            self.state[:] = _finite_delta_update(self.state, k, v, self.beta)
        self._seen += 1
        if self.capacity == 0:
            return
        slot = self._overwrite_slot(k, k_code, fingerprint)
        if slot is None:
            if self._size < self.capacity:
                slot = self._size
                self._size += 1
            else:  # Algorithm R reservoir sampling
                j = int(self._rng.integers(0, self._seen))
                if j >= self.capacity:
                    return
                slot = j
        self._identity[slot] = k if self.exact_identity else fingerprint
        self._kq[slot] = k_code
        self._vq[slot] = v_code
        if self.bits is not None:
            self._ks[slot], self._vs[slot] = k_scale, v_scale
        self._dirty = True

    # ------------------------------------------------------------------ index
    def _ensure_index(self) -> None:
        if not self._dirty:
            return
        n = self._size
        c = min(self.n_clusters or max(1, int(n ** 0.5)), n)
        if n < self._MIN_INDEXED or c <= 1 or c <= self.probe:
            self._cent, self._members = None, []
            self._dirty = False
            return
        # FP16 epsilon underflow and large cluster sums must not poison the
        # index. Keep nonempty zero-sum/empty centroids unchanged.
        z = self._decode_keys(slice(0, n)).astype(np.result_type(self.dtype, np.float32))
        index_rng = np.random.default_rng(self._index_rng_seed)
        cent = z[index_rng.choice(n, c, replace=False)].copy()
        for _ in range(self._KMEANS_ITERS):
            a = np.argmax(z @ cent.T, axis=1)
            sums = np.zeros_like(cent)
            np.add.at(sums, a, z)
            norms = np.linalg.norm(sums, axis=1, keepdims=True)
            cent = np.divide(sums, norms + 1e-12, out=cent.copy(), where=norms > 0)
        a = np.argmax(z @ cent.T, axis=1)
        order = np.argsort(a, kind="stable").astype(
            np.int32 if n <= np.iinfo(np.int32).max else np.int64, copy=False)
        bounds = np.cumsum(np.bincount(a, minlength=c))[:-1]
        self._cent, self._members = cent.astype(self.dtype), np.split(order, bounds)
        self._dirty = False

    # ------------------------------------------------------------------- read
    def read(self, query, *, details: bool = False):
        """o(q) = g * archive_answer + (1 - g) * F^T q, with soft gate g."""
        q = self._unit(query, self.key_dim)
        with np.errstate(over="ignore", invalid="ignore"):
            fast = q @ self.state
        out, info = fast.copy(), {"fast": fast, "similarity": float("nan"),
                                  "gate": 0.0, "candidates": 0,
                                  "archive_size": self._size}
        if self._size:
            self._ensure_index()
            if self._cent is None:
                idx = np.arange(self._size)
            else:
                c = len(self._cent)
                near = np.argpartition(-(self._cent @ q), min(self.probe, c) - 1)[:self.probe]
                idx = np.concatenate([self._members[i] for i in near])
                if len(idx) == 0:
                    idx = np.arange(self._size)
            sims = np.clip(self._decode_keys(idx) @ q, -1, 1)
            m = min(self.top_m, len(idx))
            sel = np.argpartition(-sims, m - 1)[:m]
            s = sims[sel]
            if self.softmax_scale > float(np.finfo(s.dtype).max):
                s = s.astype(np.result_type(s.dtype, np.asarray(self.softmax_scale).dtype, np.float64))
            with np.errstate(over="ignore", under="ignore"):
                w = np.exp(self.softmax_scale * (s - s.max()))
            w /= w.sum()
            w = w.astype(self.dtype)
            chosen = idx[sel]
            values = self._decode(self._vq[chosen], self._vs[chosen] if self.bits is not None else self._vs)
            with np.errstate(over="ignore", invalid="ignore"):
                archive = w @ values
            if not np.isfinite(archive).all():
                archive = _scaled_read(values, w)
            top = float(s.max())
            if not self.gated:
                gate = 1.0
            elif self.gate_temperature > 0:
                gate = float(0.5 * (1.0 + np.tanh((top - self.threshold)
                                                  / (2.0 * self.gate_temperature))))
            else:
                gate = float(top >= self.threshold)
            if gate == 1.0:
                out = archive
            elif gate == 0.0:
                out = fast
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    out = gate * archive + (1.0 - gate) * fast
                if not np.isfinite(out).all():
                    out = _scaled_read(self.state, q, archive, gate=gate)
            info.update(similarity=top, gate=gate, candidates=int(len(idx)))
        if not np.isfinite(out).all():
            out = _scaled_read(self.state, q)
        return (out, info) if details else out

    # --------------------------------------------------------------- accounting
    @property
    def archive_size(self) -> int:
        return self._size

    @staticmethod
    def entry_bytes(key_dim: int, value_dim: int, bits: int | None,
                    dtype=np.float64, *, exact_identity: bool = True) -> float:
        """Logical payload: packed codes, two scales and identity metadata."""
        key_dim = _integer_dimension(key_dim, "key_dim")
        value_dim = _integer_dimension(value_dim, "value_dim")
        if not np.issubdtype(np.dtype(dtype), np.floating):
            raise ValueError("dtype must be floating")
        if bits is not None:
            bits = _integer_dimension(bits, "bits", 2)
            if bits > 8:
                raise ValueError("bits must be None or an integer in 2..8")
        if not isinstance(exact_identity, (bool, np.bool_)) or (bits is None and not exact_identity):
            raise ValueError("compact identity requires quantized bits")
        if bits is None:
            return (key_dim + value_dim) * np.dtype(dtype).itemsize
        scale_bytes = np.dtype(np.result_type(dtype, np.float32)).itemsize
        return ((key_dim + value_dim) * bits / 8 + 2 * scale_bytes
                + (key_dim * np.dtype(dtype).itemsize if exact_identity else 8))

    @property
    def bytes_of_state_and_archive(self) -> float:
        """Logical occupied payload (packed codes, scales, identity keys); excludes index."""
        state = self.key_dim * self.value_dim * self.dtype.itemsize if self.use_state else 0
        return state + self._size * self.entry_bytes(
            self.key_dim, self.value_dim, self.bits, self.dtype,
            exact_identity=self.exact_identity)

    @property
    def bytes_of_index(self) -> int:
        """Actual centroid and member-ID array payload of the current index."""
        self._ensure_index()
        if self._cent is None:
            return 0
        return self._cent.nbytes + sum(member.nbytes for member in self._members)

    @property
    def allocated_array_bytes(self) -> int:
        """Allocated persistent NumPy arrays, including spare slots and unpacked codes.

        Excludes the Python objects, allocator overhead and temporary workspaces.
        """
        arrays = (self.state, self._kq, self._vq, self._ks, self._vs)
        return (sum(a.nbytes for a in arrays) +
                (self._identity.nbytes if self.bits is not None else 0) +
                self.bytes_of_index)

    @classmethod
    def capacity_for_budget(cls, budget_bytes: float, key_dim: int, value_dim: int, *,
                            bits: int | None = 8, use_state: bool = True,
                            dtype=np.float64, probe: int = 4,
                            n_clusters: int | None = None, exact_identity: bool = True) -> int:
        """Largest capacity fitting logical packed payload + matching index.

        Assumes the supplied clustering settings; not a process RAM estimate.
        """
        key_dim = _integer_dimension(key_dim, "key_dim")
        value_dim = _integer_dimension(value_dim, "value_dim")
        probe = _integer_dimension(probe, "probe")
        if n_clusters is not None:
            n_clusters = _integer_dimension(n_clusters, "n_clusters")
        state = key_dim * value_dim * np.dtype(dtype).itemsize if use_state else 0
        if not np.isfinite(budget_bytes) or budget_bytes < state:
            raise ValueError("budget_bytes must be finite and cover the state payload")
        per = cls.entry_bytes(key_dim, value_dim, bits, dtype, exact_identity=exact_identity)

        def total(cap: int) -> float:
            c = min(n_clusters or max(1, int(cap ** 0.5)), cap)
            if cap < cls._MIN_INDEXED or c <= probe or c <= 1:
                return state + cap * per
            id_bytes = 4 if cap <= np.iinfo(np.int32).max else 8
            return state + cap * per + c * key_dim * np.dtype(dtype).itemsize + cap * id_bytes

        lo, hi = 0, int(max(budget_bytes - state, 0) // per) + 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if total(mid) <= budget_bytes else (lo, mid - 1)
        return lo
