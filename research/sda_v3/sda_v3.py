"""Small FP64 reference for P. Keys and queries are normalized internally."""
import json
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp, softmax, gammaln

if __package__:
    from .numerics import VALUE_LIMIT, bank_id, real_array, signal_of_units, top_matches, unit_rows
    from .switching import SwitchingPrior
else:
    from numerics import VALUE_LIMIT, bank_id, real_array, signal_of_units, top_matches, unit_rows
    from switching import SwitchingPrior

ROOT = Path(__file__).resolve().parent / 'data'
LEVELS = (0., .4, 1., 1.5)


def _array(x, width):
    v = real_array(x)
    if v.shape != (width,):
        raise ValueError(f'Expected {width} finite components')
    return v


def _unit(x):
    return unit_rows(_array(x, 32)[None, :])[0]


def _checked(x):
    if not np.isfinite(x).all():
        raise FloatingPointError('Nonfinite V3 state or prediction')
    return x


@lru_cache(maxsize=3)
def _kernel(noise):
    z = np.linspace(-1., 1., 4001)
    u = (np.arange(400)+.5)*.1
    a = np.sqrt(32.)/noise
    terms = 31*np.log(u) - u**2/2 + z[:,None]*(u*a)
    with np.errstate(under="ignore"):  # Negligible radial tails.
        logratio = (logsumexp(terms,axis=1) - a*a/2 + np.log(.1)
                    - 15*np.log(2.) - gammaln(16))
    return z, logratio


class DiscardMemory:
    """Write N records, seal once, then query. No key deduplication.

    Keys and queries must be finite, real and nonzero. Values are finite, real
    and bounded by 1e300 per component. Array payload excludes history/cache.
    """
    def __init__(self, n=512, seed=0):
        if not isinstance(n, (int, np.integer)) or n not in (128,512,2048):
            raise ValueError('The supplied parameter banks cover N=128,512,2048 only')
        self.n = int(n)
        self.b = self.n//2
        self.rng = np.random.default_rng([seed,101,self.n])
        self.keys = np.empty((self.b,32))
        self.values = np.empty((self.b,16))
        self.state = np.zeros((32,16))
        self.count = 0
        self.sealed = False
        self.log_evidence = deque(maxlen=32)
        self.switcher = SwitchingPrior()

    @property
    def payload_bytes(self):
        return self.keys.nbytes + self.values.nbytes + self.state.nbytes

    def _choose(self):
        a = bank_id(signal_of_units(self.keys, self.values))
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
        if np.max(np.abs(v)) > VALUE_LIMIT:
            raise ValueError(f'Value magnitude exceeds {VALUE_LIMIT:g}')
        if self.count < self.b:
            self.keys[self.count],self.values[self.count] = k,v
            if self.count+1 == self.b:
                self._choose()
        else:
            j = self.rng.integers(self.count+1)
            x,y = (self.keys[j],self.values[j]) if j < self.b else (k,v)
            with np.errstate(under="ignore"):
                candidate = _checked(self.state + self.rate*np.outer(x,y-x@self.state))
            if j < self.b:
                self.keys[j],self.values[j] = k,v
            self.state[:] = candidate
        self.count += 1

    def seal(self):
        if self.sealed or self.count != self.n:
            raise RuntimeError('Seal once, after exactly N writes')
        if self.penalty is not None:
            x,r = self.keys,self.penalty
            with np.errstate(under="ignore"):
                fit = np.linalg.solve(x.T@x+r*np.eye(32),x.T@self.values+r*self.state)
            self.state[:] = _checked(fit)
        self.sealed = True
        return self

    def reset_history(self):
        self.log_evidence.clear()
        self.switcher.reset()

    def read(self, query, mode='fixed'):
        """Adaptive and switching histories are separate. Reset between streams."""
        if not self.sealed:
            raise RuntimeError('Seal before reading')
        if mode not in ('fixed','uniform','adaptive','switching'):
            raise ValueError('Use fixed, uniform, adaptive or switching')
        q = _unit(query)
        with np.errstate(under="ignore"):
            return self._read(q, mode)

    def _read(self, q, mode):
        f = q@self.state
        scores = self.keys@q
        indices, best, gap, exact = top_matches(scores[None, :], q[None, :], self.keys)
        j = indices[0]
        if mode == 'fixed':
            w,t,h = self.gate
            g = expit((best[0]+w*gap[0]-t)/h)
            return _checked(g*self.values[j]+(1-g)*f)
        if exact[0]:
            result = self.values[j].copy()
            evidence = np.array([0.,-1000.,-1000.,-1000.])
        else:
            ratios = np.array([np.exp(np.interp(scores,*_kernel(n))) for n in LEVELS[1:]])
            pi = np.full(4,.25)
            if mode == 'adaptive' and self.log_evidence:
                e = np.array(self.log_evidence)
                total = e.sum(axis=0)
                shared = logsumexp(total)-np.log(4)
                independent = np.sum(logsumexp(e,axis=1)-np.log(4))
                p = expit(shared-independent)
                pi = p*softmax(total)+(1-p)*pi
            elif mode == 'switching':
                pi = self.switcher.prior()
            missing = self.n-self.b
            evidence = np.log((missing+np.r_[0.,ratios.sum(axis=1)])/self.n)
            weights = pi[1:]@ratios
            norm = missing+weights.sum()
            # Normalize before multiplication to avoid huge likelihood-value products.
            result = (weights/norm)@self.values + (missing/norm)*(pi@self.scale)*f
        _checked(result)
        if mode == 'adaptive':
            self.log_evidence.append(evidence)
        elif mode == 'switching':
            self.switcher.observe(evidence)
        return result
