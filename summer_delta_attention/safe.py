"""Experimental SafeSDA cache for post-prefill, single-token decoding.

A fixed, causal importance-selected archive and a rolling recent window are
combined with a rejected-record delta state and a bounded ridge correction.
This is a NumPy reference, not a fused kernel or a replacement for prefill.
"""
from __future__ import annotations

from copy import copy

from numbers import Integral, Real

import numpy as np


def _integer(name, value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _scalar(name, value, low, high=None, *, strict=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not np.isfinite(value) or (value <= low if strict else value < low) or (high is not None and value > high):
        raise ValueError(f"invalid {name}")
    return value


def _real_array(value, name, shape=None):
    x = np.asarray(value)
    if x.dtype.kind not in "fiu" or (shape is not None and x.shape != shape):
        raise ValueError(f"{name} must be a real array" + (f" of shape {shape}" if shape is not None else ""))
    # Bound the reference arithmetic to the finite float32 range.
    if not np.isfinite(x).all() or np.any(np.abs(x.astype(np.float64)) > np.finfo(np.float32).max):
        raise ValueError(f"{name} must contain finite float32-range values")
    return x.astype(np.float64)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _softmax(scores):
    with np.errstate(under="ignore"):
        z = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        return z / z.sum(axis=-1, keepdims=True)


def causal_attention_mass(keys, queries, *, scale=None, observation_window=16):
    """Return (KV heads, prefix tokens) importance using observed prefix only.

    keys: (G,N,D); queries: (H,M,D), covering the *last* M prefix positions,
    with 1 <= M <= N, H divisible by G (contiguous GQA head groups).
    The last min(M, observation_window) queries are used. Future positions
    within the observed suffix are masked before softmax. No answer labels.
    """
    k = _real_array(keys, "keys")
    q = _real_array(queries, "queries")
    if k.ndim != 3 or q.ndim != 3:
        raise ValueError("keys and queries must be rank-three arrays")
    g, n, d = k.shape
    h, m, dq = q.shape
    if min(g, d, h) < 1 or h % g or dq != d or not 1 <= m <= n:
        raise ValueError("invalid prefix/GQA dimensions")
    w = min(m, _integer("observation_window", observation_window, 1))
    s = d ** -0.5 if scale is None else _scalar("scale", scale, 0, strict=True)
    # Float64 intermediates avoid FP16/FP32 accumulation overflow.
    z = (q[:, -w:].reshape(g, h // g, w, d) @ k[:, None].swapaxes(-1, -2)) * s
    if not np.isfinite(z).all():
        raise FloatingPointError("nonfinite attention scores")
    mask = np.arange(n)[None, :] <= np.arange(n - w, n)[:, None]
    z = np.where(mask, z, -np.inf)
    return _softmax(z).sum(axis=(1, 2))


class SafeSDA:
    """Bounded per-KV-head cache with a fixed prefetched older archive.

    The input tensors are already projected (and, for RoPE, rotated).
    Construct with :meth:`from_prefix`, then call :meth:`step` once per new
    token. All heads share the same number of records but select separately.
    The cap counts allocated K/V arrays and FP32 delta matrices, not prefill,
    Python objects, temporaries, model weights or framework allocator memory.
    """

    def __init__(self, keys, values, queries, *, budget_bytes, recent_window=64,
                 observation_window=16, beta=0.2, ridge=32.0, mix=0.1,
                 relative_clip=0.1, scale=None, storage_dtype=np.float32,
                 delta_enabled=True, archive_capacity=None, gate="fixed"):
        k = _real_array(keys, "keys")
        v = _real_array(values, "values")
        q = _real_array(queries, "queries")
        if k.ndim != 3 or v.ndim != 3 or q.ndim != 3:
            raise ValueError("prefix keys, values and queries must be rank three")
        g, n, d = k.shape
        if min(g, d, v.shape[-1], q.shape[0]) < 1 or v.shape[:2] != (g, n):
            raise ValueError("invalid KV dimensions")
        if q.shape[0] % g or q.shape[-1] != d or not (1 <= q.shape[1] <= n if n else q.shape[1] == 0):
            raise ValueError("invalid query/GQA dimensions")
        self.groups = g
        self.heads = q.shape[0]
        self.key_dim = d
        self.value_dim = v.shape[-1]
        if not isinstance(gate, str) or gate not in ("fixed", "adaptive"):
            raise ValueError("gate must be 'adaptive' or 'fixed'")
        self.gate = gate
        self.budget_bytes = _integer("budget_bytes", budget_bytes, 1)
        self.recent_window = _integer("recent_window", recent_window, 1)
        observation_window = _integer("observation_window", observation_window, 1)
        self.beta = _scalar("beta", beta, 0, 2)
        self.ridge = _scalar("ridge", ridge, 0, strict=True)
        self.mix = _scalar("mix", mix, 0, 0.1)
        self.relative_clip = _scalar("relative_clip", relative_clip, 0, 0.1)
        self.scale = d ** -0.5 if scale is None else _scalar("scale", scale, 0, strict=True)
        if not isinstance(delta_enabled, (bool, np.bool_)):
            raise ValueError("delta_enabled must be boolean")
        self.delta_enabled = bool(delta_enabled)
        self.storage_dtype = np.dtype(storage_dtype)
        if self.storage_dtype not in (np.dtype("float16"), np.dtype("float32")):
            raise ValueError("storage_dtype must be float16 or float32")
        record_bytes = (d + self.value_dim) * self.storage_dtype.itemsize
        matrix_bytes = d * self.value_dim * 4 if self.delta_enabled else 0
        maximum = (self.budget_bytes - matrix_bytes) // record_bytes
        self.capacity = maximum if archive_capacity is None else _integer("archive_capacity", archive_capacity, 1)
        if not 1 <= self.capacity <= maximum:
            raise ValueError("budget cannot hold the requested archive plus delta state")
        k = self._packed(k, "keys")
        v = self._packed(v, "values")
        self._keys = np.zeros((g, self.capacity, d), dtype=self.storage_dtype)
        self._values = np.zeros((g, self.capacity, self.value_dim), dtype=self.storage_dtype)
        self._state = np.zeros((g, d, self.value_dim), dtype=np.float32) if self.delta_enabled else None

        # Leave one slot for the first decode token. The old archive is fixed;
        # the rest of the slots form a rolling recent window.
        w = min(self.recent_window, self.capacity - 1, n)
        self._older = min(self.capacity - 1 - w, n - w)
        self._recent = w
        self.discarded_count = n - self.retained_count
        if n:
            mass = causal_attention_mass(k, q, scale=self.scale, observation_window=observation_window)
            for j in range(g):
                # Stable tie-break by lower original position. Store in
                # chronological order; the old selection is never refreshed.
                old = np.sort(np.argsort(-mass[j, :n-w], kind="stable")[:self._older])
                keep = np.concatenate((old, np.arange(n-w, n)))
                self._keys[j, :len(keep)] = k[j, keep]
                self._values[j, :len(keep)] = v[j, keep]
                if self.delta_enabled:
                    rejected = np.ones(n, dtype=bool)
                    rejected[keep] = False
                    for t in np.flatnonzero(rejected):
                        self._state[j] = self._updated(self._state[j], k[j, t], v[j, t])

    @classmethod
    def from_prefix(cls, keys, values, queries, **kwargs):
        """Initialize from observed prefix Q/K/V; an empty prefix is supported."""
        return cls(keys, values, queries, **kwargs)

    def _packed(self, x, name):
        if np.any(np.abs(x) > np.finfo(self.storage_dtype).max):
            raise ValueError(f"{name} exceeds storage dtype range")
        return x.astype(self.storage_dtype)

    def _updated(self, state, key, value):
        k = _unit(key.astype(np.float64))
        s = state.astype(np.float64)
        updated = s + self.beta * np.outer(k, value.astype(np.float64) - k @ s)
        if not np.isfinite(updated).all() or np.any(np.abs(updated) > np.finfo(np.float32).max):
            raise FloatingPointError("delta update exceeds finite FP32 range")
        return updated.astype(np.float32)

    @property
    def payload_bytes(self):
        """Allocated persistent numerical payload, summed across KV heads."""
        return self._keys.nbytes + self._values.nbytes + (0 if self._state is None else self._state.nbytes)

    @property
    def payload_bytes_per_head(self):
        return self.payload_bytes // self.groups

    @property
    def retained_count(self):
        return self._older + self._recent

    def archive(self):
        """Copies of currently valid K/V (diagnostic; extra workspace)."""
        return self._keys[:, :self.retained_count].copy(), self._values[:, :self.retained_count].copy()

    def delta_state(self):
        """Copy of the state, or None for the matched pure-KV control."""
        return None if self._state is None else self._state.copy()

    def read(self, query, *, details=False):
        """Read current cache without mutation. query: (H,D); returns (H,Dv)."""
        q = _real_array(query, "query", (self.heads, self.key_dim))
        if not self.retained_count:
            out = np.zeros((self.heads, self.value_dim), np.float64)
            info = {"base": out.copy(), "correction": out.copy(), "gate": np.zeros(self.heads), "fallback": np.zeros(self.heads, bool)}
            return (out, info) if details else out
        x = self._keys[:, :self.retained_count].astype(np.float64)
        y = self._values[:, :self.retained_count].astype(np.float64)
        q = q.reshape(self.groups, self.heads // self.groups, self.key_dim)
        scores = (q @ x.swapaxes(-1, -2)) * self.scale
        if not np.isfinite(scores).all():
            raise FloatingPointError("nonfinite attention scores")
        weights = _softmax(scores)
        a = weights @ y
        gate = np.zeros(a.shape[:2])
        correction = np.zeros_like(a)
        fallback = np.zeros(a.shape[:2], dtype=bool)
        if self.discarded_count and self.delta_enabled and self.mix and self.relative_clip:
            gate.fill(1.)
            if self.gate == "adaptive":
                pressure = min(1., self.discarded_count / self.retained_count)
                gate = pressure * (1. - weights.max(axis=-1))
            xn = _unit(x)
            identity = np.eye(self.key_dim)
            for g in range(self.groups):
                try:
                    with np.errstate(over="raise", invalid="raise", under="ignore"):
                        r = np.linalg.solve(xn[g].T @ xn[g] + self.ridge * identity,
                                            xn[g].T @ y[g] + self.ridge * self._state[g])
                        c = self.mix * (_unit(q[g]) @ r - a[g])
                    if not np.isfinite(c).all():
                        raise FloatingPointError("nonfinite correction")
                    limit = self.relative_clip * np.linalg.norm(a[g], axis=-1, keepdims=True)
                    norm = np.linalg.norm(c, axis=-1, keepdims=True)
                    correction[g] = gate[g, :, None] * c * np.minimum(1., limit / np.maximum(norm, 1e-12))
                except (np.linalg.LinAlgError, FloatingPointError):
                    # Never inject an invalid ridge readout into attention.
                    fallback[g] = True
                    gate[g] = 0.
        base = a.reshape(self.heads, self.value_dim)
        corr = correction.reshape(base.shape)
        out = base + corr
        info = {"base": base, "correction": corr, "gate": gate.reshape(self.heads), "fallback": fallback.reshape(self.heads)}
        return (out, info) if details else out

    def step(self, query, key, value, *, details=False):
        """Append one token (current K/V visible), then read that token.

        At capacity, only the oldest rolling record is evicted. Rejected prefix
        and evicted records feed the delta, never retained records. Validation
        and the candidate delta update precede cache mutation.
        """
        q = _real_array(query, "query", (self.heads, self.key_dim))
        k = self._packed(_real_array(key, "key", (self.groups, self.key_dim)), "key")
        v = self._packed(_real_array(value, "value", (self.groups, self.value_dim)), "value")
        # Stage the append and any eviction until the output cast succeeds.
        candidate = copy(self)
        candidate._keys = self._keys.copy()
        candidate._values = self._values.copy()
        end = self.retained_count
        if end == self.capacity:
            candidate.discarded_count += 1
            if self.delta_enabled:
                candidate._state = np.stack([
                    self._updated(self._state[g], self._keys[g, self._older],
                                  self._values[g, self._older])
                    for g in range(self.groups)
                ])
            candidate._keys[:, self._older:end-1] = self._keys[:, self._older+1:end]
            candidate._values[:, self._older:end-1] = self._values[:, self._older+1:end]
            end -= 1
        else:
            candidate._recent += 1
        candidate._keys[:, end] = k
        candidate._values[:, end] = v
        result = candidate.read(q, details=details)
        self._keys, self._values, self._state = candidate._keys, candidate._values, candidate._state
        self._recent = candidate._recent
        self.discarded_count = candidate.discarded_count
        return result
