"""Small FP64 reference for P. Inputs are normalized internally. No Torch required."""
import json
from collections import deque
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import expit, logsumexp, softmax, gammaln

ROOT = Path(__file__).resolve().parent / 'data'
LEVELS = (0., .4, 1., 1.5)

def _array(x, width):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (width,) or not np.isfinite(v).all():
        raise ValueError(f'Expected {width} finite components')
    return v

def _unit(x):
    x = _array(x, 32)
    maximum = abs(x).max()
    if maximum == 0:
        raise ValueError('A key or query must be nonzero')
    x = x / maximum
    return x / np.linalg.norm(x)

@lru_cache(maxsize=3)
def _kernel(noise):
    z = np.linspace(-1., 1., 4001)
    u = (np.arange(400)+.5)*.1
    a = np.sqrt(32.)/noise
    terms = 31*np.log(u) - u**2/2 + z[:,None]*(u*a)
    logratio = (logsumexp(terms,axis=1) - a*a/2 + np.log(.1)
                - 15*np.log(2.) - gammaln(16))
    return z, logratio

class DiscardMemory:
    """Fixed horizon. Write N records, seal once, then query. No key deduplication."""
    def __init__(self, n=512, seed=0):
        if n not in (128,512,2048):
            raise ValueError('The supplied parameter banks cover N=128,512,2048 only')
        self.n = n
        self.b = n//2
        self.rng = np.random.default_rng([seed,101,n])
        self.keys = np.empty((self.b,32))
        self.values = np.empty((self.b,16))
        self.state = np.zeros((32,16))
        self.count = 0
        self.sealed = False
        self.log_evidence = deque(maxlen=32)

    @property
    def payload_bytes(self):
        return self.keys.nbytes + self.values.nbytes + self.state.nbytes

    def _choose(self):
        x,y = self.keys,self.values
        off = np.sum((x.T@y)**2) - np.dot(np.sum(x*x,axis=1),np.sum(y*y,axis=1))
        a = .8 if 32*off/(16*self.b*(self.b-1)) >= .4 else 0.
        pre = f'{self.n}-{a}-'
        p = json.loads((ROOT/'locked.json').read_text())
        c = json.loads((ROOT/'scales.json').read_text())
        self.rate = p[pre+'miss']
        self.penalty = p[pre+'finalP']
        self.gate = p[pre+'P']
        self.scale = np.array([c[pre+f'P-{s}'] for s in LEVELS])

    def write(self, key, value):
        if self.count == self.n:
            raise RuntimeError('Horizon reached')
        k,v = _unit(key),_array(value,16)
        if self.count < self.b:
            self.keys[self.count],self.values[self.count] = k,v
            if self.count+1 == self.b:
                self._choose()
        else:
            j = self.rng.integers(self.count+1)
            x,y = (self.keys[j],self.values[j]) if j < self.b else (k,v)
            self.state += self.rate*np.outer(x,y-x@self.state)
            if j < self.b:
                self.keys[j],self.values[j] = k,v
        self.count += 1

    def seal(self):
        if self.sealed or self.count != self.n:
            raise RuntimeError('Seal once, after exactly N writes')
        if self.penalty is not None:
            x,r = self.keys,self.penalty
            self.state[:] = np.linalg.solve(x.T@x+r*np.eye(32),x.T@self.values+r*self.state)
        self.sealed = True
        return self

    def reset_history(self):
        self.log_evidence.clear()

    def read(self, query, mode='fixed'):
        """Only adaptive calls contribute to the history. Reset it between query streams."""
        if not self.sealed:
            raise RuntimeError('Seal before reading')
        if mode not in ('fixed','uniform','adaptive'):
            raise ValueError('Use fixed, uniform or adaptive')
        q = _unit(query)
        f = q@self.state
        scores = self.keys@q
        j = int(scores.argmax())
        s = scores[j]
        if mode == 'fixed':
            w,t,h = self.gate
            gap = s - np.partition(scores,-2)[-2]
            g = expit((s+w*gap-t)/h)
            return g*self.values[j]+(1-g)*f
        if s >= 1-1e-12:
            if mode == 'adaptive':
                self.log_evidence.append(np.array([0.,-1000.,-1000.,-1000.]))
            return self.values[j].copy()
        ratios = np.array([np.exp(np.interp(scores,*_kernel(n))) for n in LEVELS[1:]])
        pi = np.full(4,.25)
        if mode == 'adaptive':
            if self.log_evidence:
                e = np.array(self.log_evidence)
                total = e.sum(axis=0)
                shared = logsumexp(total)-np.log(4)
                independent = np.sum(logsumexp(e,axis=1)-np.log(4))
                p = expit(shared-independent)
                pi = p*softmax(total)+(1-p)*pi
            self.log_evidence.append(np.log((self.n-self.b+np.r_[0.,ratios.sum(axis=1)])/self.n))
        weights = pi[1:]@ratios
        return (weights@self.values + (self.n-self.b)*(pi@self.scale)*f)/(self.n-self.b+weights.sum())
