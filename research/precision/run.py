"""Run from the repo root. Use python -m research.precision.run dev test."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from research.experiment import make_data, queries_for
from .memory import Layout, expand, features, gate, read, ridge, soft_read, store, unit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
NS = (128, 512, 2048)
BITS = (32, 8, 4)
ALPHA = (0., .8)
NOISE = (0., .4, 1., 1.5)
DEV = tuple(range(2100000, 2100016))
TEST = {'A': range(2200000, 2200032), 'B': range(2300000, 2300032)}
BASE = (0., .75, 0.)
GATES = [BASE] + list(itertools.product((0., .5, 1.), (.54, .62, .68, .74, .82, .9, .98),
                                         (.02, .05, .1)))
PENALTIES = (0., 2., 16., 128., -2., -16., -128.)


def caps(n):
    return (max(n*16, 3072), n*32, n*64, n*128, n*192+4096)


def layouts(n):
    for c, b, d, m in itertools.product(caps(n), BITS, (32, 16), ('P', 'K')):
        yield Layout(n, c, b, d, m)


def key(s):
    return f'{s.n}/{s.cap}/{s.bits}/{s.d}/{s.method}'


def rates(s):
    if s.method == 'K' or s.n == s.b:
        return [0.]
    return list(dict.fromkeys([s.d/(s.n-s.b+s.d), .03, .2, .6]))


def data(seed, n, a, levels):
    k, v, ids, z, _ = make_data(seed, n)
    if a:
        w = np.random.default_rng([seed, 41, n]).normal(size=(32, 16))
        v = np.sqrt(a)*(k @ w) + np.sqrt(1-a)*v
    j = np.random.default_rng([seed, 203, n]).integers(0, np.arange(1, n+1))
    q = np.vstack([queries_for(k, ids, z, sigma) for sigma in levels])
    return k, v, j, q, np.tile(v[ids], (len(levels), 1))


def develop_one(s, inputs):
    k, v, j, queries, target = inputs
    q = unit(queries[:, :s.d])
    yy = target.astype(np.float64)
    errors = []
    for index, beta in enumerate(rates(s)):
        x, y, state = expand(s, store(s, k, v, j, beta))
        if index == 0:
            idx, top, gap, scores = features(q, x)
            near = y[idx]
            soft = np.mean((soft_read(scores, y) - yy)**2)
            g = np.stack([gate(top, gap, p) for p in GATES]).astype(np.float64)
            gg = g*g
        for lam in PENALTIES:
            f = q @ ridge(x, y, state, lam)
            # MSE(f + g*(near-f), target) as a quadratic in g.
            delta = near.astype(float)-f
            u = f-yy
            linear = 2*(u*delta).mean(axis=1)
            quad = (delta**2).mean(axis=1)
            errors.extend(np.mean(u*u)+(g @ linear+gg @ quad)/len(g[0]))
    return np.array([*errors, soft])


def config(s, index):
    if index == len(GATES)*len(PENALTIES)*len(rates(s)):
        return dict(beta=rates(s)[0], penalty=0., gate='soft')
    step, g = divmod(index, len(GATES))
    r, p = divmod(step, len(PENALTIES))
    return dict(beta=rates(s)[r], penalty=PENALTIES[p], gate=GATES[g])


def checksums():
    files = ['run.py', 'memory.py', 'codec.cpp', 'protocol.md', '../experiment.py',
             'results/policy.json', 'results/development.csv', 'integrity.py',
             'policy.py', '../sda_v3/numerics.py']
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}


def develop():
    profiles, rows = {}, []
    start = time.time()
    for n in NS:
        sums = {s: 0. for s in layouts(n)}
        for seed, alpha in itertools.product(DEV, ALPHA):
            inputs = data(seed, n, alpha, NOISE[:3])
            for s in sums:
                sums[s] += develop_one(s, inputs)
        for s, errors in sums.items():
            errors /= len(DEV)*len(ALPHA)
            # First tune the read gate alone, then jointly tune update and ridge.
            a = int(np.argmin(errors[:len(GATES)]))
            b = int(np.argmin(errors))
            profiles[key(s)] = dict(base=config(s, 0), gate_only=config(s, a),
                                    tuned=config(s, b), dev_mse=float(errors[b]))
            rows.append([s.n, s.cap, s.bits, s.d, s.method, s.b, s.size,
                         errors[0], errors[a], errors[b], errors[-1]])
        print('development', n, round(time.time()-start, 2), flush=True)
    df = pd.DataFrame(rows, columns=['n','cap','bits','d','method','b','bytes',
                                    'base','gate_only','tuned','soft32'])
    df.to_csv(OUT/'development.csv', index=False)
    (OUT/'policy.json').write_text(json.dumps(profiles, indent=2, sort_keys=True)+'\n')
    (OUT/'freeze.json').write_text(json.dumps(checksums(), indent=2)+'\n')
    print(df.groupby(['method', 'd'])[['base','gate_only','tuned','soft32']].mean())


def evaluate(s, inputs, policy):
    """Share query scores only across ablations with bit-identical archives."""
    k, v, j, queries, target = inputs
    q = unit(queries[:, :s.d])
    payload = store(s, k, v, j, policy['base']['beta'])
    used = payload.nbytes
    x, y, state = expand(s, payload)
    idx, top, gap, scores = features(q, x)
    near = y[idx]
    soft = soft_read(scores, y)
    predictions = []
    for label in ('base', 'gate_only', 'tuned'):
        p = policy[label]
        if p['gate'] == 'soft':
            predictions.append(soft)
            continue
        if p['beta'] != policy['base']['beta']:
            other = store(s, k, v, j, p['beta'])
            end = s.b*s.pair_bytes
            assert np.array_equal(payload[:end], other[:end])
            state = expand(s, other)[2]
        f = q @ ridge(x, y, state, p['penalty'])
        g = gate(top, gap, p['gate'])[:, None]
        predictions.append(g*near + (1-g)*f)
    return used, np.stack([np.mean((pred-target).reshape(len(NOISE), -1)**2, axis=1)
                           for pred in [*predictions, soft]], axis=1)


def test():
    from .integrity import policy_id, record_cohort
    if checksums() != json.loads((OUT/'freeze.json').read_text()):
        raise ValueError('Code, protocol or policy changed after development')
    policies = json.loads((OUT/'policy.json').read_text())
    ids = {name: policy_id(name, p) for name, p in policies.items()}
    start = time.time()
    for cohort, seeds in TEST.items():
        if ('A' in sys.argv or 'B' in sys.argv) and cohort not in sys.argv:
            continue
        rows = []
        for n in NS:
            for seed, a in itertools.product(seeds, ALPHA):
                inputs = data(seed, n, a, NOISE)
                for s in layouts(n):
                    used, errors = evaluate(s, inputs, policies[key(s)])
                    for sigma, scores in zip(NOISE, errors):
                        rows.append([cohort,seed,n,a,s.cap,s.bits,s.method,s.d,s.b,
                                     used,s.state_bytes,ids[key(s)],sigma,*scores])
            print('test', cohort, n, round(time.time()-start, 2), flush=True)
        df = pd.DataFrame(rows, columns=['cohort','seed','n','alpha','cap','bits','method',
                                         'd','b','bytes','state_bytes','policy_id','sigma',
                                         'base','gate_only','tuned','soft32'])
        assert df.bytes.le(df.cap).all() and np.isfinite(df.tuned).all()
        df.to_csv(OUT/f'test_{cohort}.csv.gz', index=False,
                  compression={'method':'gzip', 'mtime':0, 'compresslevel':4})
        record_cohort(OUT, cohort)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    if 'dev' in sys.argv:
        develop()
    if 'test' in sys.argv:
        test()
