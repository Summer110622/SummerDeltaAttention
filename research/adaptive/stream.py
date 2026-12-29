"""Byte-bounded FIFO, prefix reservoir and optional guarded delta state."""
import ctypes as ct
from functools import lru_cache
import operator
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from research.precision.memory import Layout, unit, _unmasked

_LIMIT = 1_000_000


@lru_cache(maxsize=1)
def _native():
    with tempfile.TemporaryDirectory() as tmp:
        so = str(Path(tmp) / 'adaptive.so')
        subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-fno-math-errno',
                        '-ffp-contract=off', '-shared',
                        '-fPIC', str(Path(__file__).resolve().with_name('stream.cpp')),
                        '-o', so], check=True)
        lib = ct.CDLL(so)
    I, F, P = ct.c_int, ct.c_float, ct.c_void_p
    lib.stream_extend.argtypes = [I]*6 + [F] + [P]*4 + [I]
    lib.stream_fold.argtypes = [I]*5 + [F, P]
    lib.stream_extend.restype = lib.stream_fold.restype = I
    lib.ordered_product.argtypes = [I]*3 + [P]*3
    lib.ordered_product.restype = None
    return lib


def _index(x):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError('Expected an integer')
    try:
        return operator.index(x)
    except TypeError as error:
        raise ValueError('Expected an integer') from error


def _arrays(k, v, j, d, low, count):
    k, v, j = map(_unmasked, (k, v, j))
    if (k.ndim != 2 or k.shape[1] != 32 or v.shape != (len(k), 16)
            or k.dtype.kind not in 'iuf' or not np.isfinite(k).all()
            or v.dtype.kind not in 'iuf' or not np.isfinite(v).all()
            or np.any(v > 1e10) or np.any(v < -1e10)
            or j.shape != (count,) or (count and j.dtype.kind not in 'iu')
            or (count and (np.any(j < 0) or np.any(j > np.arange(low, low+count))))):
        raise ValueError('Invalid input, shape or prefix draw')
    return (unit(k[:, :d]), np.require(v, dtype=np.float32, requirements=['C','A']),
            np.require(j, dtype=np.int32, requirements=['C','A']))


class Bank:
    """Incremental store. Each draw is consumed on a FIFO departure.

    state=True allocates a delta matrix from the start, False keeps only KV.
    'auto' starts KV-only and switches on overflow. Replaying displaced slots
    in current reservoir order can give a different delta matrix vs True.
    """
    __slots__ = ('_max', '_after', '_w', '_beta', '_buf', '_n', '_failed')

    def __init__(self, cap, bits, d, beta, state, window):
        cap, bits, d, w = map(_index, (cap, bits, d, window))
        if (np.ma.is_masked(beta) or np.ndim(beta) or np.asarray(beta).dtype.kind not in 'iuf'
                or not 0 <= beta <= 1 or w < 0):
            raise ValueError('Invalid update rate or FIFO length')
        auto = isinstance(state, str) and state == 'auto'
        if not auto and not isinstance(state, (bool, np.bool_)):
            raise ValueError("state must be True, False or 'auto'")
        self._w, self._beta, self._n, self._failed = w, float(beta), 0, False
        self._max = Layout(_LIMIT, cap, bits, d, 'P' if state and not auto else 'K')
        self._after = Layout(_LIMIT, cap, bits, d, 'P') if auto else self._max
        if self._after.b < w + 2:
            raise ValueError('Window leaves fewer than two reservoir slots')
        self._buf = np.zeros(max(self._max.size, self._after.size), np.uint8)

    @property
    def allocated_bytes(self):
        """Resident payload allocation, excluding scalar counters and config."""
        return self._buf.nbytes

    @property
    def has_state(self):
        return self._max.method == 'P'

    def __len__(self):
        return self._n

    @property
    def layout(self):
        if self._failed or self._n < 2:
            raise ValueError('Need at least two valid records')
        s = self._max
        return Layout(self._n, s.cap, s.bits, s.d, s.method)

    def _ingest(self, k, v, j):
        # Crossing the KV-only limit within a batch splits the write in two.
        offset = draw = 0
        while offset < len(k):
            s = self._max
            split = s is not self._after
            if split and self._n == s.b:
                status = _native().stream_fold(s.b, self._after.b, self._w,
                          s.d, s.bits, self._beta, self._buf.ctypes.data)
                if status >= 0:
                    self._failed = True
                    raise FloatingPointError(f'Unsafe update folding slot {status}')
                self._max = self._after
                self._buf[self._after.size:] = 0
                continue
            count = len(k)-offset
            if split:
                count = min(count, s.b-self._n)
            status = _native().stream_extend(self._n, count, s.b, self._w,
                        s.d, s.bits, self._beta, k[offset:].ctypes.data,
                        v[offset:].ctypes.data, j[draw:].ctypes.data,
                        self._buf.ctypes.data, int(self.has_state))
            if status >= 0:
                self._failed = True
                raise FloatingPointError(f'Unsafe update at record {status}')
            offset += count
            draw += max(0, count - max(0, self._w-self._n))
            self._n += count

    def extend(self, k, v, j):
        """Write a batch. j holds exactly one valid draw per FIFO departure."""
        k = _unmasked(k)
        if self._failed or k.ndim != 2 or len(k) + self._n > _LIMIT:
            raise ValueError('Invalid batch or unavailable bank')
        a = max(0, self._n-self._w)
        count = max(0, self._n+len(k)-self._w)-a
        self._ingest(*_arrays(k, v, j, self._max.d, a, count))

    def append(self, k, v, j=None):
        """Write one event. Omit j while filling the FIFO."""
        self.extend(_unmasked(k)[None], _unmasked(v)[None],
                    [] if j is None else _unmasked(j)[None])

    def snapshot(self):
        """Return an independent compact array accepted by memory.expand."""
        s, w = self.layout, self._w
        stride = s.pair_bytes
        out = np.empty(s.size, np.uint8)
        received = min(self._n, w)
        prefix = (s.b-received)*stride
        out[:prefix] = self._buf[:prefix]
        if received:
            start = (self._max.b-w)*stride
            head = self._n % w if self._n >= w else 0
            size = (received-head)*stride
            out[prefix:prefix+size] = self._buf[start+head*stride:start+received*stride]
            out[prefix+size:s.b*stride] = self._buf[start:start+head*stride]
        if s.state_bytes:
            pos = self._max.b*stride
            out[s.b*stride:] = self._buf[pos:pos+s.state_bytes]
        return out


def pack(k, v, j, cap, bits, d, beta, state, window):
    """Write once. j is the full n-vector used by V3; its last w entries are unused."""
    k = _unmasked(k)
    if k.ndim != 2 or not 2 <= len(k) <= _LIMIT:
        raise ValueError('Invalid batch length')
    bank = Bank(cap, bits, d, beta, state, window)
    if len(k) < bank._w + 2:
        raise ValueError('At least two records outside the window are required')
    bank._ingest(*_arrays(k, v, j, bank._max.d, 0, len(k)))
    return bank.snapshot()
