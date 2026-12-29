"""Adaptive SDA CPU reference. Inference requires only frozen policy and packed data."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from research.precision.memory import Layout, unit, expand, features, gate, ridge
from .stream import Bank, pack

ROOT=Path(__file__).resolve().parent
THRESHOLDS=np.array([.4,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1.,1.1],float)
NBINS=len(THRESHOLDS)+1

def layout(n,cap,bits,d,state):
    """Resolve payload size without looking at keys, target values or future queries."""
    if state=='auto':
        state=Layout(n,cap,bits,d,'K').b<n
    return Layout(n,cap,bits,d,'P' if state else 'K')

def bins(idx,top,gap,b,w):
    # A winner in the FIFO has a different prior under a recency-biased workload.
    return np.searchsorted(THRESHOLDS,top+.25*gap)+NBINS*(idx>=b-w)

def attention(scores,y,temperature):
    z=temperature*(scores-scores.max(axis=1,keepdims=True))
    weight=np.exp(z)
    return (weight/weight.sum(axis=1,keepdims=True))@y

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
    if np.ndim(queries)!=2 or np.shape(queries)[1]!=32:
        raise ValueError('Queries must have shape [number,32]')
    q=unit(queries[:,:s.d])
    idx,top,gap,scores=features(q,x)
    return x,y,state,q,idx,top,gap,scores

def predict(p,prepared):
    x,y,state,q,idx,top,gap,scores=prepared
    if p['mode']=='soft':
        return attention(scores,y,p['temperature'])
    fallback=q@ridge(x,y,state,p['penalty'])
    if p['mode']=='nearest':
        g=gate(top,gap,p['gate'])[:,None]
        return g*y[idx]+(1-g)*fallback
    if p['mode']!='null':
        raise ValueError('Unknown read mode')
    # Missing-slot mass is 1-a. The missing-slot value is r/(1-a) * fallback.
    # Separate r allows uncertain predictions to shrink toward zero.
    which=bins(idx,top,gap,len(x),p['window'])
    a,r=np.asarray(p['weights'],dtype=np.float32)[which].T
    avg=attention(scores,y,p['temperature'])
    return a[:,None]*avg+r[:,None]*fallback

def read(p,buf,queries):
    with np.errstate(over='raise',invalid='raise'):
        out=predict(p,prepare(p,buf,queries))
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite result')
    return out

def load_policy(cap,bits,profile='mix',method='WDN',path=None):
    """cap in KiB. Read the shared frozen configuration for 512 writes."""
    with open(path or ROOT/'results'/'policies.json') as fh:
        entries=json.load(fh)
    for p in entries:
        if (p['cap'],p['bits'],p['profile'],p['method'])==(cap,bits,profile,method):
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
        draws=self.rng.integers(0,np.arange(lo+1,hi+1))
        self.bank.extend(k,v,draws)

    def append(self,k,v):
        self.extend(np.asanyarray(k)[None],np.asanyarray(v)[None])

    def snapshot(self):
        if len(self.bank)!=self.policy['n']:
            raise ValueError('Calibrated reader requires the declared number of writes')
        return self.bank.snapshot()

    def read(self,q):
        return read(self.policy,self.snapshot(),q)
