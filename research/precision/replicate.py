"""Replay the prior settings and repeat the matched study on independent streams.

From the repository root run python -m research.precision.replicate fit test.
Use --check to verify the raw bytes, every design cell and the paired tables.
"""
import hashlib
import itertools
import json
import sys

from . import run
from .integrity import policy_id
from .memory import Layout, read, store
from .policy import choose, frozen
from .summarize import holm, paired
import numpy as np
import pandas as pd

OUT = run.ROOT / 'replications'
EXTRA = tuple(k*1024 for k in (3, 4, 6, 10, 12, 14, 15, 17))
NEW = range(3200000, 3200064)
ARMS = {
    'fixed': tuple(itertools.chain.from_iterable(run.TEST.values())),
    'fresh': NEW,
    'extra32': range(3120000, 3120032),
    'extra64': range(3160000, 3160064),
    'extra_fresh': NEW,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit():
    """Match the original development grid, then select a format per family."""
    options = [Layout(512, c, b, d, m) for c, b, d, m in
               itertools.product(EXTRA, run.BITS, (32, 16), 'PK')]
    losses = dict.fromkeys(options, 0.)
    for seed, alpha in itertools.product(run.DEV, run.ALPHA):
        sample = run.data(seed, 512, alpha, run.NOISE[:3])
        for s in options:
            losses[s] += run.develop_one(s, sample)
    grid = {}
    for s, loss in losses.items():
        i = int(np.argmin(loss))
        grid[run.key(s)] = dict(tuned=run.config(s, i),
                                 dev_mse=loss[i]/(len(run.DEV)*len(run.ALPHA)))
    (OUT/'extra.json').write_text(json.dumps(grid, indent=2, sort_keys=True)+'\n')


def design(arm):
    if arm.startswith('extra'):
        grid = json.loads((OUT/'extra.json').read_text())
        for c, m in itertools.product(EXTRA, 'PK'):
            options = [Layout(512, c, b, d, m)
                       for b, d in itertools.product(run.BITS, (32, 16))]
            s = min(options, key=lambda x: (grid[run.key(x)]['dev_mse'], -x.d, x.size))
            yield s, grid[run.key(s)]['tuned']
    elif arm == 'fixed':
        # Selected layouts and parameters only. No archived targets drive selection.
        prior = json.loads((OUT/'prior.json').read_text())
        for name, p in prior.items():
            n, cap, b, d, m = name.split('/')
            yield Layout(int(n), int(cap), int(b), int(d), m), p
    else:
        for n in run.NS:
            for cap, bits, method in itertools.product(run.caps(n), run.BITS, 'PK'):
                s = choose(n, cap, bits, method)
                yield s, frozen()[run.key(s)]['tuned']


def evaluate(arm):
    rows = []
    settings = list(design(arm))
    for n in sorted({s.n for s, _ in settings}):
        for seed, alpha in itertools.product(ARMS[arm], run.ALPHA):
            k, v, draws, q, y = run.data(seed, n, alpha, run.NOISE[:3])
            for s, params in settings:
                if s.n != n:
                    continue
                buf = store(s, k, v, draws, params['beta'])
                prediction = read(s, buf, q, params)
                losses = np.mean((prediction-y).reshape(3, -1)**2, axis=1)
                rows.append([seed, alpha, n, s.cap, s.bits, s.method, s.d, s.b, buf.nbytes,
                             policy_id(run.key(s), params), *losses])
        print(arm, n, len(rows), flush=True)
    df = pd.DataFrame(rows, columns=['seed','alpha','n','cap','bits','method','d','b',
                                     'bytes','policy_id','noise0','noise04','noise1'])
    df.to_csv(OUT/f'{arm}.csv.gz', index=False,
              compression={'method':'gzip', 'mtime':0, 'compresslevel':4})


def summarize(arm):
    df = pd.read_csv(OUT/f'{arm}.csv.gz', float_precision='round_trip')
    seeds = set(ARMS[arm])
    metrics = ['noise0', 'noise04', 'noise1']
    cols = ['n','cap','bits','method','d','b','bytes','policy_id']
    expected = {(s.n,s.cap,s.bits,s.method,s.d,s.b,s.size,policy_id(run.key(s),p))
                for s,p in design(arm)}
    valid = (len(expected) == (16 if arm.startswith('extra') else 90)
             and len(df) == len(expected)*len(seeds)*len(run.ALPHA)
             and set(df[cols].itertuples(index=False, name=None)) == expected
             and set(df.seed) == seeds and set(df.alpha) == set(run.ALPHA)
             and not df.duplicated(cols+['seed','alpha']).any()
             and np.isfinite(df[metrics]).all().all() and (df[metrics] >= 0).all().all()
             and (df.bytes <= df.cap).all())
    if not valid:
        raise ValueError(f'Invalid design or measurement in {arm}')
    df['mse'] = df[metrics].mean(axis=1)
    groups = ['n','cap'] if arm.startswith('extra') else ['n','cap','bits']
    rows = []
    for _, block in df.groupby(groups):
        pv = block.pivot(index=['seed','alpha'], columns='method', values='mse')
        means = pv.groupby(level='seed').mean()
        effects = (pv.K-pv.P).groupby(level='alpha').mean()
        line = dict(arm=arm, n=block.n.iloc[0], cap=block.cap.iloc[0], seeds=len(means))
        for m in 'PK':
            selected = block[block.method == m]
            line[m] = means[m].mean()
            for col in ['bits','d','b','bytes']:
                line[f'{m}_{col}'] = selected[col].iloc[0]
        line.update(paired(means.K-means.P), independent=effects.loc[0.], linear=effects.loc[.8])
        rows.append(line)
    table = pd.DataFrame(rows)
    table['holm'] = holm(table.p.to_numpy())
    return table


def seal():
    paths = [run.ROOT/'replicate.py', run.OUT/'freeze.json', OUT/'prior.json', OUT/'extra.json',
             *(OUT/f'{arm}.csv.gz' for arm in ARMS)]
    return {str(p.relative_to(run.ROOT)):digest(p) for p in paths}


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    if 'fit' in sys.argv:
        fit()
    if 'test' in sys.argv:
        for arm in ARMS:
            evaluate(arm)
        (OUT/'manifest.json').write_text(json.dumps(seal(), indent=2)+'\n')
    if 'test' in sys.argv or '--check' in sys.argv:
        if seal() != json.loads((OUT/'manifest.json').read_text()):
            raise ValueError('Replication files or protocol changed')
        summary = pd.concat([summarize(a) for a in ARMS], ignore_index=True)
        if '--check' in sys.argv:
            pd.testing.assert_frame_equal(summary, pd.read_csv(OUT/'summary.csv'),
                                          atol=1e-12, rtol=1e-9)
        else:
            summary.to_csv(OUT/'summary.csv', index=False)
        print(summary.groupby('arm').size())
