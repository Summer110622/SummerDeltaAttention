"""Sensitivity to the softmax scale grid for B and WD, holding WDN fixed."""
import argparse
import json
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from ..data import alphas, bits, caps, dev, sample, seeds
from ..model import ROOT, attention, layout, prepare, read, store
from ..stats import holm
from ..stream import _native

SCALES = (24., 32., 40., 64.)
CELLS = tuple(product(('B', 'WD'), caps, bits))
FRESH = range(8300000, 8300128)
PROBES = ((32, 8), (8, 4))
ROW = ['seed', 'alpha', 'method', 'cap', 'bits']


def configurations(method, cap, bits):
    """Match train_one's layout search. A plain softmax ignores the state."""
    for d in (16, 32):
        full = layout(512, cap * 1024, bits, d, False).b == 512
        modes = [True] if method == 'B' else (['auto'] if full else ['auto', False])
        for state in modes:
            s = layout(512, cap * 1024, bits, d, state)
            planned = layout(512, cap * 1024, bits, d, state is not False)
            window = 0 if method == 'B' else min(64, planned.b - 2)
            yield dict(method=method, n=512, cap=cap, bits=bits, d=d, state=state,
                       beta=0., window=window, bytes=s.size, retained=s.b,
                       state_bytes=s.state_bytes, mode='soft', profile='mix')


SHAPES = [p for cell in CELLS for p in configurations(*cell)]


def develop(seed):
    losses = np.zeros((len(SHAPES), len(SCALES)))
    for alpha in alphas:
        k, v, j, q, target, _ = sample(seed, alpha)
        for i, p in enumerate(SHAPES):
            _, y, *_, scores = prepare(p, store(p, k, v, j), q[:768])
            for t, scale in enumerate(SCALES):
                error = attention(scores, y, scale) - target[:768]
                losses[i, t] += np.mean(error**2) / len(alphas)
    return losses


def choose(original, pool):
    """Keep the original optimized gate/softmax unless a new option wins on dev."""
    loss = np.mean(pool.map(develop, dev), axis=0)
    winners = {cell: original[cell] for cell in CELLS}
    for i, p in enumerate(SHAPES):
        cell = p['method'], p['cap'], p['bits']
        t = loss[i].argmin()
        if loss[i, t] < winners[cell]['dev_mse'] - 1e-12:
            winners[cell] = dict(p, dev_mse=float(loss[i, t]), temperature=SCALES[t])
    return winners


def evaluate(job):
    seed, plans, fresh = job
    rows = []
    for alpha in alphas:
        k, v, j, q, target, _ = sample(seed, alpha)
        for (method, cap, bits), p in plans.items():
            buf = store(p, k, v, j)
            if buf.nbytes != p['bytes'] or buf.nbytes > cap * 1024:
                raise ValueError('Inconsistent archive size')
            # Reuse the original batch shape on the published streams.
            z = read(p, buf, q[:768] if fresh else q)
            mse = np.mean((z[:768] - target[:768])**2)
            rows.append([seed, alpha, method, cap, bits, mse])
    return rows


def collect(pool, split, plans, fresh=False):
    jobs = [(s, plans, fresh) for s in split]
    rows = [row for group in pool.map(evaluate, jobs, chunksize=1) for row in group]
    values = pd.DataFrame(rows, columns=ROW + ['mse']).set_index(ROW).mse
    if (not values.index.is_unique or not np.isfinite(values).all()
            or len(values) != len(plans) * len(split) * len(alphas)):
        raise ValueError('Invalid evaluation rows')
    return values


def paired(values, key, split):
    part = values.xs(key, level=ROW[2:])
    series = part.groupby('seed').mean().reindex(split)
    if len(part) != len(split) * len(alphas) or series.isna().any():
        raise ValueError(f'Missing seed or signal level in {key}')
    return series


def contrast(x, y):
    test = ttest_rel(x, y)
    ci = test.confidence_interval()
    return [x.mean(), y.mean(), (x-y).mean(), ci.low, ci.high, test.pvalue]


STATS = ['wdn', 'baseline', 'diff', 'lo95', 'hi95', 'p']


def published(pool, original, winners, out):
    changed = {key: p for key, p in winners.items() if p != original[key]}
    replay = collect(pool, seeds, changed)
    replay.to_csv(out / 'scale_replay.csv.gz', compression={'method': 'gzip', 'mtime': 0})
    raw = pd.read_csv(ROOT / 'results/test.csv.gz', float_precision='round_trip')
    grouped = raw[(raw.profile == 'mix') & raw.task.isin(['uniform', 'recent'])].groupby(ROW)
    if not grouped.task.nunique().eq(2).all() or not grouped.size().eq(2).all():
        raise ValueError('Incomplete original mixture')
    old = grouped.mse.mean()
    if not replay.index.isin(old.index).all():
        raise ValueError('Replay key missing from the original study')
    new = old.copy()
    new.update(replay)
    rows = []
    for key in CELLS:
        m, c, b = key
        x = paired(old, ('WDN', c, b), seeds)
        for name, data, policies in [('original', old, original), ('extended', new, winners)]:
            p = policies[key]
            rows.append([m, c, b, name, p['mode'], p.get('temperature'),
                         *contrast(x, paired(data, key, seeds))])
    cols = ['control', 'cap', 'bits', 'family', 'mode', 'scale', *STATS]
    table = pd.DataFrame(rows, columns=cols)
    groups = ['control', 'family']
    table['holm24'] = table.groupby(groups).p.transform(holm)
    table.to_csv(out / 'scale_comparison.csv', index=False)
    print(table.assign(lower=(table.holm24 < .05) & (table['diff'] < 0),
                       higher=(table.holm24 < .05) & (table['diff'] > 0))
          .groupby(groups)[['lower', 'higher']].sum(), flush=True)


def additional(pool, original, winners, out):
    """Two diagnostics chosen after inspecting the published results."""
    if set(FRESH).intersection((*dev, *seeds)):
        raise ValueError('Overlapping evaluation streams')
    plans = {}
    for c, b in PROBES:
        plans['WDN', c, b] = original['WDN', c, b]
        plans['original', c, b] = original['B', c, b]
        plans['extended', c, b] = winners['B', c, b]
    data = collect(pool, FRESH, plans, fresh=True)
    data.to_csv(out / 'fresh.csv.gz', compression={'method': 'gzip', 'mtime': 0})
    rows = []
    for c, b in PROBES:
        x = paired(data, ('WDN', c, b), FRESH)
        for name in ('original', 'extended'):
            rows.append([c, b, name, *contrast(x, paired(data, (name, c, b), FRESH))])
    table = pd.DataFrame(rows, columns=['cap', 'bits', 'control', *STATS])
    table['holm4'] = holm(table.p)
    table.to_csv(out / 'fresh_summary.csv', index=False)
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / 'results/policies.json').read_text())
    original = {(p['method'], p['cap'], p['bits']): p for p in frozen if p['profile'] == 'mix'}
    _native()
    with get_context('fork').Pool(args.jobs) as pool:
        winners = choose(original, pool)
        (args.output / 'scale_policy.json').write_text(
            json.dumps(list(winners.values()), indent=2, allow_nan=False) + '\n')
        published(pool, original, winners, args.output)
        additional(pool, original, winners, args.output)


if __name__ == '__main__':
    main()
