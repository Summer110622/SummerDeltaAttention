"""Replay frozen SDA V3 controls on two fresh evaluation blocks."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'

import argparse
from functools import lru_cache
import hashlib
from io import BytesIO
import itertools
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import zipfile

import numpy as np
import pandas as pd
from research.precision.memory import Layout, store, expand, unit, features, ridge, gate

ROOT = Path(__file__).resolve().parent / 'controls'
DIGEST = '7e545404c5a87aac7cff42f987771bd25a5f3e98e07083c0ed871e87327240dc'
SOURCES = {'sda': ['SDA', 'Archive-fit-ext'], 'sparse': ['KV-window', 'KV-null-ridge'],
           'nullstate': ['SDA-null'], 'full': ['Full-softmax']}
COLS = ['seed', 'alpha', 'cap', 'bits', 'method', 'task', 'bytes', 'mse']


def freeze(path):
    """Extract fixed parameters and reference scores, without executing external code."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    frozen, reference = [], []
    with zipfile.ZipFile(path) as z:
        for task, sub in [('uniform', ''), ('teacher', 'teacher/')]:
            root = 'SDA-Attention-benchmark/' + sub
            for family, methods in SOURCES.items():
                dev = pd.read_csv(BytesIO(z.read(root+family+'_dev.csv')), float_precision='round_trip')
                selected = dev[dev.method.isin(methods)]
                for row in selected.to_dict('records'):
                    basic = {k: row[k] for k in ('method', 'cap', 'bits', 'bytes', 'dev_mse')}
                    basic.update(task=task, d=row.get('d', 32))
                    if 'settings' in row:
                        basic.update(json.loads(row['settings']))
                    else:
                        basic.update({k: row[k] for k in ('beta', 'scale', 'threshold', 'penalty')
                                      if k in row and pd.notna(row[k])})
                    frozen.append(basic)
                prev = pd.read_csv(BytesIO(z.read(root+family+'.csv.gz')), compression='gzip',
                                   float_precision='round_trip')
                ref = prev[(prev.seed == 5500000) & prev.method.isin(methods)].copy()
                ref['task'] = task
                ref['mse'] = ref[['e0', 'e04', 'e1']].mean(axis=1)
                reference.append(ref[COLS])
    assert len(frozen) == 246
    ROOT.mkdir(exist_ok=True)
    (ROOT/'policies.json').write_text(json.dumps(frozen, indent=1, sort_keys=True, allow_nan=False)+'\n')
    pd.concat(reference, ignore_index=True).to_csv(ROOT/'reference.csv', index=False)


@lru_cache(maxsize=1)
def policies():
    rows = json.loads((ROOT/'policies.json').read_text())
    return {(r['method'], r['cap'], r['bits'], r['task']): r for r in rows}


def predict(p, q, x, y, state):
    """Policies use the original temperature and the original order of FP32 operations."""
    method = p['method']
    if method in ('SDA', 'Archive-fit-ext') and p['gate'] != 'soft':
        idx, top, gap, _ = features(q, x)
        f = q @ ridge(x, y, state, p['penalty'])
        g = gate(top, gap, p['gate'])[:, None]
        return g*y[idx] + (1-g)*f
    scores = q @ x.T
    default = float(np.sqrt(32)) if p['task'] == 'teacher' else 32.
    scale = p.get('scale', default)
    if method == 'Full-softmax':
        z = scores * scale
        w = np.exp(z-z.max(1, keepdims=True))
    else:
        peak = scores.max(1, keepdims=True)
        w = np.exp(scale*(scores-peak))
    den = w.sum(1, keepdims=True)
    val = (w / den) @ y
    if method not in ('SDA-null', 'KV-null-ridge'):
        return val
    logz = (scale*peak + np.log(den)).astype(float)
    f = q @ ridge(x, y, state, p['penalty'])
    null = 1 / (1 + np.exp(logz-scale*p['threshold']))
    return val + null*(f-val.astype(float))


def evaluate(seed):
    from research.adaptive.data import alphas, caps, bits, sample
    result = []
    frozen = policies()
    for alpha in alphas:
        k, v, j, q, y, t = sample(seed, alpha)
        assert q.shape == (1152, 32) and y.shape == (1152, 16) and t.shape == (384, 16)
        queries = {d: unit(q[:, :d]) for d in (16, 32)}

        # Reuse a decoded workspace only if the entire stored byte layout and draws match.
        @lru_cache(maxsize=256)
        def unpack(n, size, b, d, family, beta, ordered):
            s = Layout(n, size, b, d, family)
            buf = store(s, k[-n:], v[-n:], np.arange(n) if ordered else j, beta)
            assert buf.nbytes == size
            return expand(s, buf)

        @lru_cache(maxsize=256)
        def errors(key):
            method, c, b, task = key
            p = frozen[key]
            family = 'P' if method in ('SDA', 'SDA-null') else 'K'
            s = Layout(512, c*1024 if c else p['bytes'], b, p['d'], family)
            n = s.b if method == 'KV-window' else 512
            ordered = n < 512 or method == 'Full-softmax'
            assert s.size == p['bytes']
            x, vals, state = unpack(n, s.size, b, s.d, family, p.get('beta', 0.), ordered)
            truth = t if task == 'teacher' else y
            pred = predict(p, queries[s.d][:len(truth)], x, vals, state)
            e = ((pred-truth)**2).reshape(-1,384*16).mean(1)
            assert np.isfinite(e).all()
            return e

        for cap, b in itertools.product(caps, bits):
            for methods in SOURCES.values():
                for method in methods:
                    c = 0 if method == 'Full-softmax' else cap
                    for target in ('uniform', 'teacher'):
                        key = (method, c, b, target)
                        used = frozen[key]['bytes']
                        if used > cap*1024:
                            assert not c
                            continue
                        tasks = ['teacher'] if target == 'teacher' else ['uniform', 'recent', 'early']
                        for task, e in zip(tasks, errors(key), strict=True):
                            result.append([seed, alpha, cap, b, method, task, used, float(e)])
        unpack.cache_clear()
        errors.cache_clear()
    return result


def check():
    prev = pd.read_csv(ROOT/'reference.csv', float_precision='round_trip')
    actual = pd.DataFrame(evaluate(5500000), columns=COLS)
    actual = actual[actual.task.isin(['uniform', 'teacher'])].copy()
    actual.loc[actual.method == 'Full-softmax','cap'] = 0
    actual = actual.drop_duplicates()
    merged = prev.merge(actual, on=COLS[:-1], validate='1:1')
    assert len(merged) == len(prev) == len(actual) == 492
    gap = (merged.mse_x - merged.mse_y).abs()
    print('Replay MSEs:', len(gap), 'maximum absolute deviation:', gap.max(), flush=True)
    np.testing.assert_allclose(merged.mse_y, merged.mse_x, atol=1e-12, rtol=1e-10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', type=Path)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    if args.freeze is not None:
        freeze(args.freeze)
        return
    from research.adaptive.data import seeds
    start = monotonic()
    check()
    if args.check_only:
        return
    rows = []
    with get_context('fork').Pool(2) as pool:
        for i, batch in enumerate(pool.imap(evaluate, seeds), 1):
            rows.extend(batch)
            if i % 8 == 0:
                print(i, '/', len(seeds), round(monotonic()-start, 1), 's', flush=True)
    df = pd.DataFrame(rows, columns=COLS)
    assert len(df) == 126*len(seeds)*2*4
    assert not df.duplicated(COLS[:6]).any()
    assert (df.bytes <= df.cap*1024).all()
    df.to_csv(ROOT/'test.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    print('Rows:', len(df), 'seconds:', round(monotonic()-start, 1))


if __name__ == '__main__':
    main()
