"""Bounded, single-pass storage for the precision study. Run on Linux with g++."""
import ctypes as ct
from math import gamma
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from research.sda_v3.numerics import signal_of_units

# For rotationally invariant 32-D keys, the squared projection length
# onto 16 coordinates is Beta(8, 8). Off-diagonal products see (E R)^2.
SIGNAL_SCALE = {32: 1., 16: (gamma(8.5)*gamma(16)/(gamma(8)*gamma(16.5)))**2}


def _unmasked(a):
    if np.ma.is_masked(a):
        raise ValueError("Masked data are not supported")
    return np.asarray(a)



@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as tmp:
        so = str(Path(tmp) / 'codec.so')
        subprocess.run(['g++', '-std=c++17', '-O3', '-ffp-contract=off', '-shared',
                        '-fPIC', str(Path(__file__).with_name('codec.cpp')), '-o', so],
                       check=True)
        lib = ct.CDLL(so)
    integer, pointer = ct.c_int, ct.c_void_p
    lib.ingest.argtypes = [integer]*4 + [ct.c_float] + [pointer]*4 + [integer]
    lib.expand.argtypes = [integer]*3 + [pointer, integer] + [pointer]*3
    lib.ingest.restype = integer
    lib.expand.restype = None
    return lib


def unit(a):
    x = _unmasked(a)
    if x.dtype.kind not in 'iuf' or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite real matrix')
    x = np.asarray(x, dtype=np.float64, order='C')
    peak = np.abs(x).max(axis=1, keepdims=True)
    if np.any(peak == 0) or not np.isfinite(peak).all():
        raise ValueError('Zero or unrepresentable key after projection')
    x = x / peak
    return np.ascontiguousarray(x / np.linalg.norm(x, axis=1, keepdims=True), np.float32)


@dataclass(frozen=True)
class Layout:
    n: int
    cap: int
    bits: int
    d: int
    method: str

    def __post_init__(self):
        if (any(type(i) is not int for i in (self.n, self.cap, self.bits, self.d))
                or self.bits not in (4, 8, 32) or self.d not in (16, 32)
                or self.method not in ('P', 'K') or not 2 <= self.n <= 1_000_000
                or self.b < 2):
            raise ValueError('Invalid layout or insufficient space for two pairs')

    def width(self, size):
        return size*self.bits//8 + (4 if self.bits != 32 else 0)

    @property
    def state_bytes(self):
        return 16*self.width(self.d) if self.method == 'P' else 0

    @property
    def pair_bytes(self):
        return self.width(self.d) + self.width(16)

    @property
    def b(self):
        return min(self.n, (self.cap-self.state_bytes)//self.pair_bytes)

    @property
    def size(self):
        return self.state_bytes + self.b*self.pair_bytes


def store(layout, keys, values, draws, beta):
    """Return the only persistent data array. Caller supplies the event stream."""
    s = layout
    k, v, j = map(_unmasked, (keys, values, draws))
    if (np.ma.is_masked(beta) or k.shape != (s.n, 32) or v.shape != (s.n, 16) or v.dtype.kind not in 'iuf'
            or not np.isfinite(v).all() or np.any(v > 1e10) or np.any(v < -1e10)
            or j.shape != (s.n,) or j.dtype.kind not in 'iu' or np.any(j < 0)
            or np.any(j > np.arange(s.n)) or not 0 <= beta <= 1):
        raise ValueError('Invalid inputs to precision experiment')
    x = unit(k[:, :s.d])
    y = np.ascontiguousarray(v, dtype=np.float32)
    j = np.ascontiguousarray(j, dtype=np.int32)
    payload = np.empty(s.size, dtype=np.uint8)
    failed = library().ingest(s.n, s.b, s.d, s.bits, beta, x.ctypes.data, y.ctypes.data,
                              j.ctypes.data, payload.ctypes.data, int(s.method == 'P'))
    if failed >= 0:
        raise FloatingPointError(f'Recurrent update outside the safe range at record {failed}')
    assert payload.nbytes <= s.cap
    return payload


def expand(s, payload):
    if (np.ma.is_masked(payload) or payload.dtype != np.uint8 or payload.shape != (s.size,)
            or not payload.flags.c_contiguous):
        raise ValueError('Wrong storage buffer')
    x = np.empty((s.b, s.d), np.float32)
    y = np.empty((s.b, 16), np.float32)
    state = np.zeros((16, s.d), np.float32)
    library().expand(s.b, s.d, s.bits, payload.ctypes.data, int(s.method == 'P'),
                     x.ctypes.data, y.ctypes.data, state.ctypes.data)
    if not all(np.isfinite(a).all() for a in (x, y, state)) or not x.any(axis=1).all():
        raise ValueError('Invalid decoded array')
    # FP32 keys were already normalized once, just like the query.
    # A second rounding can move an exact match behind an adjacent FP32 key.
    return (x if s.bits == 32 else unit(x)), y, state.T


def ridge(x, y, state, penalty):
    if penalty < 0:
        # The projection changes the scale of the statistic before coding.
        # No additional correction is assumed for quantization distortion.
        threshold = .4 * SIGNAL_SCALE[x.shape[1]]
        score = signal_of_units(x, y, threshold=threshold)
        penalty = -penalty if score >= threshold else 0.
    if not penalty:
        return state
    return np.linalg.solve(x.T @ x + penalty*np.eye(x.shape[1], dtype=np.float32),
                           x.T @ y + penalty*state)


def features(q, x):
    scores = q @ x.T
    idx = scores.argmax(axis=1)
    top = np.partition(scores, -2, axis=1)[:, -2:]
    # Resolve ambiguous maxima by direct distances on stored directions.
    for i in np.flatnonzero(top[:, 1]-top[:, 0] < 1e-5):
        near = np.flatnonzero(scores[i] >= top[i, 1]-1e-5)
        delta = x[near].astype(float) - q[i]
        idx[i] = near[np.sum(delta**2, axis=1).argmin()]
    return idx, top[:, 1], top[:, 1]-top[:, 0], scores


def soft_read(scores, y):
    w = np.exp(32*(scores-scores.max(axis=1, keepdims=True)))
    return (w / w.sum(axis=1, keepdims=True)) @ y


def gate(score, gap, params):
    w, tau, h = params
    z = score + w*gap - tau
    if not h:
        return (z >= 0).astype(np.float32)
    return 1/(1 + np.exp(-np.clip(z/h, -80, 80)))


def read(s, payload, queries, params):
    """Rebuild all transient data from bytes for each batch, including K ridge."""
    with np.errstate(over='raise', invalid='raise'):
        out = _read(s, payload, queries, params)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite prediction')
    return out


def _read(s, payload, queries, params):
    x, y, state = expand(s, payload)
    queries = _unmasked(queries)
    if queries.ndim != 2 or queries.shape[1] != 32:
        raise ValueError("Expected a matrix of 32-dimensional queries")
    q = unit(queries[:, :s.d])
    idx, top, gap, scores = features(q, x)
    if params['gate'] == 'soft':
        return soft_read(scores, y)
    f = q @ ridge(x, y, state, params['penalty'])
    g = gate(top, gap, params['gate'])[:, None]
    return g*y[idx] + (1-g)*f
