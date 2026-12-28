"""Post-review diagnostics with the old selected settings. No tuning.

python -m research.precision.sensitivity
PYTHONPATH=/path/to/146787d python research/precision/sensitivity.py --legacy
"""
import argparse
import hashlib
import json
from pathlib import Path

from research.precision import run
from research.precision.memory import Layout, expand, read, store
import numpy as np
import pandas as pd
from scipy.stats import t

OUT = Path(__file__).resolve().parent / 'replications'
OLD = json.loads((OUT / 'prior.json').read_text())


def jitter():
    """Perturb the two base directions of the audit, without the three zero entries."""
    s = Layout(512, 8192, 4, 32, 'P')
    p = OLD[run.key(s)]
    rows = []
    for seed in range(64):
        draws = np.random.default_rng([seed, 203, 512]).integers(0, np.arange(1, 513))
        rng = np.random.default_rng([seed, 123])
        noise = rng.normal(size=(512, 32))
        # Reuse identical pseudo-random numbers for each value interval.
        targets = {}
        for width in (0., .01, 1.):
            generator = np.random.default_rng([seed, 123])
            generator.normal(size=noise.shape)
            values = generator.uniform(-width, width, size=(512, 16))
            values[0] = 1
            targets[width] = values
        for sd in (.003, .02, .05, .1):
            keys = np.full((512, 32), -1/7)
            keys[:, 0] = 1
            keys[0, 1:] = 4/7
            keys += sd * noise
            keys /= np.linalg.norm(keys, axis=1, keepdims=True)
            for width, values in targets.items():
                buf = store(s, keys, values, draws, p['beta'])
                peak = np.abs(read(s, buf, keys[:1], p)).max()
                rows.append((seed, sd, width, float(peak)))
    df = pd.DataFrame(rows, columns=['seed', 'key_sd', 'value_halfwidth', 'peak'])
    if not np.isfinite(df.peak).all():
        raise FloatingPointError('Nonfinite perturbation result')
    return df


def projection():
    """Change only the threshold. Both predictions use the revised FP32 path."""
    from research.sda_v3.numerics import signal_of_units
    from research.precision.memory import SIGNAL_SCALE
    rows = []
    for cap in (4096, 8192):
        s = Layout(128, cap, 32, 16, 'K')
        p = OLD[run.key(s)]
        for seed in range(3150000, 3150064):
            for alpha in run.ALPHA:
                k, v, j, q, y = run.data(seed, 128, alpha, run.NOISE[:3])
                buf = store(s, k, v, j, 0.)
                x, labels, _ = expand(s, buf)
                score = signal_of_units(x, labels)
                old = dict(p, penalty=-p['penalty'] if score >= .4 else 0.)
                raw = np.mean((read(s, buf, q, old)-y)**2)
                adjusted = np.mean((read(s, buf, q, p)-y)**2)
                rows.append((cap, seed, alpha, score, int(score >= .4),
                             int(score >= .4*SIGNAL_SCALE[16]), raw, adjusted))
    df = pd.DataFrame(rows, columns=['cap', 'seed', 'alpha', 'signal', 'original_ridge',
                                    'corrected_ridge', 'original_mse', 'corrected_mse'])
    for cap, group in df.groupby('cap'):
        avg = group.groupby('seed')[['original_mse', 'corrected_mse']].mean()
        d = avg.corrected_mse - avg.original_mse
        print(cap, *avg.mean(), 'paired 95% CI', t.interval(.95, 63, loc=d.mean(), scale=d.sem()))
    return df


def save_or_check(name, df, check):
    path = OUT / name
    if check:
        pd.testing.assert_frame_equal(pd.read_csv(path), df, rtol=2e-5, atol=1e-10)
    else:
        df.to_csv(path, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--legacy', action='store_true')
    args = parser.parse_args()
    if args.legacy:
        for name, digest in {
            'memory.py': '3e935d29bb4a55d6552f0bdf95eb7ccafab9f99665e1aadccb717a408e6e4592',
            'codec.cpp': 'ed6a42d5afba26a8baa6961772080a53f91d6d55390ab99f42df7d3c7ba63a3b',
        }.items():
            if hashlib.sha256((run.ROOT / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Set PYTHONPATH to a checkout of 146787d')
    else:
        save_or_check('projection.csv', projection(), args.check)
    trials = jitter()
    print(trials.groupby(['key_sd', 'value_halfwidth']).peak.agg(
        over100=lambda x: (x > 100).sum(), over1m=lambda x: (x > 1e6).sum(), peak='max'))
    save_or_check('jitter_legacy.csv' if args.legacy else 'jitter.csv', trials, args.check)
