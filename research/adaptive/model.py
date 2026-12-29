"""Adaptive SDA CPU reference. Inference requires only frozen policy and packed data."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from research.precision.memory import Layout, unit, expand, gate, ridge, _unmasked
from .stream import Bank, pack, _native

ROOT=Path(__file__).resolve().parent
THRESHOLDS=np.array([.4,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1.,1.1],float)
NBINS=len(THRESHOLDS)+1

def layout(n,cap,bits,d,state):
    """Resolve payload size without looking at keys, target values or future queries."""
    if state=='auto':
        state=Layout(n,cap,bits,d,'K').b<n
    return Layout(n,cap,bits,d,'P' if state else 'K')

def stable_product(left, right):
    """FP32 dot products in increasing coordinate order for every query.

    BLAS implementations can use different accumulators even for different
    rows of the same tile. Vectorize over output columns, never over terms
    of a reduction. This also gives the single-row reader the same path.
    """
    left, right = np.asarray(left), np.asarray(right)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError('Incompatible product shapes')
    rows, depth = left.shape
    width = right.shape[1]
    if max(rows, depth, width) > np.iinfo(np.int32).max:
        raise ValueError('Product dimensions too large')
    if left.dtype != np.float32 or right.dtype != np.float32:
        return np.einsum('ik,kj->ij', left, right, optimize=False)
    a = np.require(left, requirements=['C', 'A'])
    b = np.require(right, requirements=['C', 'A'])
    out = np.empty((rows, width), np.float32)
    _native().ordered_product(rows, depth, width, a.ctypes.data, b.ctypes.data,
                              out.ctypes.data)
    return out


def stable_features(q, x):
    """Top score, runner-up gap and winner with V3's distance tie-break."""
    scores = stable_product(q, x.T)
    rows = np.arange(len(scores))
    idx = scores.argmax(axis=1)
    top = scores[rows, idx]
    scores[rows, idx] = -np.inf
    gap = top - scores.max(axis=1)
    scores[rows, idx] = top
    for i in np.flatnonzero(gap < 1e-5):
        near = np.flatnonzero(scores[i] >= top[i] - 1e-5)
        delta = x[near].astype(np.float64) - q[i]
        idx[i] = near[np.sum(delta**2, axis=1).argmin()]
    return idx, top, gap, scores


def bins(idx,top,gap,b,w):
    # A winner in the FIFO has a different prior under a recency-biased workload.
    return np.searchsorted(THRESHOLDS,top+.25*gap)+NBINS*(idx>=b-w)

def attention(scores,y,temperature):
    z=temperature*(scores-scores.max(axis=1,keepdims=True))
    weight=np.exp(z)
    return stable_product(weight/weight.sum(axis=1,keepdims=True), y)

def candidate_key(p):
    return p['d'],p['state'],p['window'],p['beta']

def store(p,k,v,j):
    if len(k)!=p['n']:
        raise ValueError('Choose a policy for the intended stream length')
    return pack(k,v,j,p['cap']*1024,p['bits'],p['d'],p['beta'],p['state'],p['window'])

def decode(p,buf):
    s=layout(p['n'],p['cap']*1024,p['bits'],p['d'],p['state'])
    return s,expand(s,buf)

def prepare(p,buf,queries):
    s,(x,y,state)=decode(p,buf)
    queries = _unmasked(queries)
    if (queries.ndim != 2 or queries.shape[1] != 32 or
            queries.dtype.kind not in 'iuf' or not np.isfinite(queries).all()):
        raise ValueError('Queries must be finite real rows of shape [number,32]')
    q=unit(queries[:,:s.d])
    idx,top,gap,scores=stable_features(q,x)
    return x,y,state,q,idx,top,gap,scores

def calibration_weights(p):
    """Check the shared coefficients at their deployed FP32 precision."""
    weights = _unmasked(p['weights'])
    if weights.shape != (2 * NBINS, 2) or weights.dtype.kind not in 'iuf':
        raise ValueError('Expected one real coefficient pair per calibration bin')
    if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights > 1):
        raise ValueError('Calibration coefficients must be finite and in [0, 1]')
    weights = weights.astype(np.float32, copy=False)
    if np.any(weights.sum(axis=1) > 1):
        raise ValueError('Calibration weights exceed the simplex')
    # A rounded FP32 sum can hide a small excess in legacy policy files.
    # Subtract the larger component from one (exact if it is >= 1/2).
    # Repair only the returned array, leaving caller-owned data unchanged.
    a, r = weights.T
    excess = np.minimum(a, r) > 1 - np.maximum(a, r)
    if excess.any():
        weights = weights.copy()
        limit = 1 - a[excess]
        weights[excess, 1] = np.where(a[excess] >= .5, limit,
                                      np.nextafter(r[excess], np.float32(0)))
    return weights


def predict(p,prepared):
    x,y,state,q,idx,top,gap,scores=prepared
    if p['mode']=='soft':
        return attention(scores,y,p['temperature'])
    fallback=stable_product(q, ridge(x,y,state,p['penalty']))
    if p['mode']=='nearest':
        g=gate(top,gap,p['gate'])[:,None]
        return g*y[idx]+(1-g)*fallback
    if p['mode']!='null':
        raise ValueError('Unknown read mode')
    # This is a regression mixture. The residual 1-a includes shrinkage
    # and is not an estimate of the probability of a missing record.
    which=bins(idx,top,gap,len(x),p['window'])
    a,r=calibration_weights(p)[which].T
    avg=attention(scores,y,p['temperature'])
    return a[:,None]*avg+r[:,None]*fallback

def read(p,buf,queries):
    with np.errstate(over='raise',invalid='raise'):
        out=predict(p,prepare(p,buf,queries))
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite result')
    return out

def load_policy(cap,bits,profile='mix',method='WDN',path=None):
    """Read the revised policy for 512 writes. Supply path for prior archives."""
    with open(path or ROOT/'revision'/'results'/'policies.json') as fh:
        entries=json.load(fh)
    for p in entries:
        if (p['cap'],p['bits'],p['profile'],p['method'])==(cap,bits,profile,method):
            if p['mode'] == 'null':
                calibration_weights(p)
            return p
    raise ValueError('No matching calibrated policy')

class AdaptiveSDA:
    """Incremental, budgeted writer. Seed drives prefix sampling, not the data."""
    def __init__(self,policy,seed=0):
        self.policy=p=policy
        self.bank=Bank(p['cap']*1024,p['bits'],p['d'],p['beta'],p['state'],p['window'])
        self.rng=np.random.default_rng(seed)

    def extend(self,k,v):
        before=len(self.bank)
        if before+len(k)>self.policy['n']:
            raise ValueError('Write exceeds calibrated horizon')
        w=self.policy['window']
        lo=max(0,before-w)
        hi=max(0,before+len(k)-w)
        # A rejected input must not shift the prefix sampling sequence.
        previous = self.rng.bit_generator.state
        try:
            draws=self.rng.integers(0,np.arange(lo+1,hi+1))
            self.bank.extend(k,v,draws)
        except Exception:
            self.rng.bit_generator.state = previous
            raise

    def append(self,k,v):
        self.extend(np.asanyarray(k)[None],np.asanyarray(v)[None])

    def snapshot(self):
        if len(self.bank)!=self.policy['n']:
            raise ValueError('Calibrated reader requires the declared number of writes')
        return self.bank.snapshot()

    def read(self,q):
        return read(self.policy,self.snapshot(),q)
