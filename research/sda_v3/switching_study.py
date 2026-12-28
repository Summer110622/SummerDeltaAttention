"""Matched post-write P readouts. Run from research/sda_v3."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, softmax
from scipy.stats import t

if __package__:
    from .numerics import real_array, top_matches, unit_rows
    from .switching import HAZARDS, level_prior, log_transition
    from .sda_v3 import DiscardMemory, LEVELS, _kernel
    from ..experiment import make_data, queries_for
else:
    from numerics import real_array, top_matches, unit_rows
    from switching import HAZARDS, level_prior, log_transition
    from sda_v3 import DiscardMemory, LEVELS, _kernel
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiment import make_data, queries_for

OUT = Path(__file__).resolve().parent / "switching_results"
DEV = range(1800000, 1800016)
TEST = range(1810000, 1810032)
GRID = ([(h,) for h in (.01, .03, .1, .3, 1.)]
        + [(h, 1.) for h in (.002, .01, .03, .1, .3)]
        + [(.002, .03, 1.), (.01, .1, 1.)])
Q = 128
NAMES = ("0", "0.4", "1", "1.5", "iid", "alternating32", "up64", "down64")
MODES = ("uniform", "adaptive", "switching")


def schedules(seed):
    pos = np.arange(Q)
    mixed = np.random.default_rng([seed, 717]).integers(4, size=Q)
    return np.stack([*(np.full(Q, i) for i in range(4)), mixed,
                     3*((pos//32) % 2), 3*(pos//64), 3*(1-pos//64)])


def sample(n, alpha, seed):
    k, e, ids, z, _ = make_data(seed, n)
    w = np.random.default_rng([seed, 41, n]).normal(size=(32, 16))
    v = np.sqrt(alpha) * (k @ w) + np.sqrt(1-alpha)*e
    mem = DiscardMemory(n=n, seed=seed)
    for key, val in zip(k, v):
        mem.write(key, val)
    mem.seal()
    qs = np.vstack([queries_for(k, ids, z, s) for s in LEVELS])
    return mem, unit_rows(qs), v[ids]


def features(mem, qs, seed):
    """Cache sufficient sums under each level, reusing each query's noise vector."""
    x, y, m = mem.keys, mem.values, mem.n - mem.b
    scores = qs @ x.T
    j, _, _, exact = top_matches(scores, qs, x)
    fallback = qs @ mem.state
    mass = np.full((len(qs), 4), m, dtype=float)
    # Store conditional predictions instead of unnormalized numerators.
    # A raw likelihood times a valid 1e293 value can exceed FP64 range.
    outputs = mem.scale[None, :, None]*fallback[:, None, :]
    for i, s in enumerate(LEVELS[1:], start=1):
        likelihood = np.exp(np.interp(scores, *_kernel(s)))
        mass[:, i] += likelihood.sum(axis=1)
        norm = mass[:, i:i+1]
        outputs[:, i] *= m / norm
        outputs[:, i] += (likelihood / norm) @ y
    loge = np.log(mass/mem.n)
    loge[exact] = [0., -1000., -1000., -1000.]
    outputs[exact] = y[j[exact], None, :]
    mass[exact] = 1.
    ix = schedules(seed)*Q+np.arange(Q)
    return qs[ix], loge[ix], mass[ix], outputs[ix]


def switching_prior(loge, hazards):
    loge = real_array(loge)
    rates = real_array(hazards)
    if rates.ndim != 1 or not rates.size or np.any((rates <= 0) | (rates > 1)):
        raise ValueError("Expected reset probabilities in (0,1]")
    if loge.ndim != 3 or loge.shape[-1] != 4:
        raise ValueError("Expected log evidence with shape (streams, queries, 4)")
    rates = rates[:, None]
    p = np.full((len(loge), len(hazards), 4), -np.log(4 * len(hazards)))
    out = np.empty_like(loge)
    for i in range(loge.shape[1]):
        out[:, i] = level_prior(p)
        p = log_transition(p, loge[:, i], rates)
    return out


def adaptive_prior(loge):
    """Existing 32-observation stationary vs independent hypothesis mixture."""
    def past(x):
        cs = np.concatenate([np.zeros_like(x[:, :1]), x.cumsum(axis=1)], axis=1)
        ix = np.arange(x.shape[1])
        return cs[:, ix]-cs[:, np.maximum(ix-32, 0)]
    total = past(loge)
    same = logsumexp(total, axis=-1, keepdims=True)-np.log(4)
    iid = past(logsumexp(loge, axis=-1, keepdims=True)-np.log(4))
    w = expit(same-iid)
    return w*softmax(total, axis=-1)+(1-w)*.25


def predictions(pi, mass, outputs):
    weights = pi * mass
    weights /= weights.sum(axis=-1, keepdims=True)
    result = np.einsum("ijk,ijkl->ijl", weights, outputs)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite batched prediction")
    return result


def samples(seeds):
    for sd in seeds:
        for n in (128, 512, 2048):
            for a in (0., .8):
                mem, qs, y = sample(n, a, sd)
                yield sd, n, a, mem, y, *features(mem, qs, sd)


def fit():
    rows = []
    for sd, n, a, _, y, _, loge, mass, outputs in samples(DEV):
        for ix, hazards in enumerate(GRID):
            pred = predictions(switching_prior(loge, hazards), mass, outputs)
            rows.append([sd, n, a, ix, *((pred-y)**2).mean(axis=(1, 2))])
    df = pd.DataFrame(rows, columns=["seed", "n", "alpha", "candidate", *NAMES])
    df.to_csv(OUT/"development.csv", index=False)
    means = df.groupby("candidate")[list(NAMES)].mean()
    means["mse"] = means.mean(axis=1)
    means["hazards"] = list(map(json.dumps, GRID))
    means.to_csv(OUT/"grid.csv")
    best = GRID[means.mse.idxmin()]
    print(means.to_string())
    (OUT/"selected.json").write_text(json.dumps(best)+"\n")


def evaluate():
    assert tuple(json.loads((OUT/"selected.json").read_text())) == HAZARDS
    assert set(DEV).isdisjoint(TEST)
    rows = []
    max_err = 0.
    for sd, n, a, mem, y, qs, loge, mass, outputs in samples(TEST):
        priors = [np.full_like(loge, .25), adaptive_prior(loge),
                  switching_prior(loge, HAZARDS)]
        pred = np.array([predictions(p, mass, outputs) for p in priors])
        if sd == TEST.start and n == 128 and a == 0:
            for i, mode in enumerate(MODES):
                for j, stream in enumerate(qs):
                    mem.reset_history()
                    check = np.array([mem.read(q, mode=mode) for q in stream])
                    max_err = max(max_err, abs(check-pred[i, j]).max())
                    np.testing.assert_allclose(check, pred[i, j], atol=2e-11, rtol=0)
        err = ((pred-y)**2).mean(axis=-1)
        for j, name in enumerate(NAMES):
            rows.append([sd, n, a, name, "all", Q, *err[:, j].mean(axis=-1)])
            if j >= 5:
                step = 32 if j == 5 else 64
                ix = (np.arange(step, Q, step)[:, None]+np.arange(4)).ravel()
                rows.append([sd, n, a, name, "first4", len(ix), *err[:, j, ix].mean(axis=-1)])
    df = pd.DataFrame(rows, columns=["seed", "n", "alpha", "schedule", "window",
                                     "queries", *MODES])
    assert len(df) == len(TEST)*6*11 and np.isfinite(df[list(MODES)]).all().all()
    df.to_csv(OUT/"raw.csv", index=False)
    pooled = df.groupby(["schedule", "window", "seed"])[list(MODES)].mean()
    summary = []
    for key, block in pooled.groupby(level=[0, 1]):
        row = dict(zip(["schedule", "window"], key))
        row.update(block.mean().to_dict())
        for m in MODES[:2]:
            diff = block.switching - block[m]
            h = t.ppf(.975, len(diff)-1)*diff.sem()
            row.update({f"minus_{m}": diff.mean(), f"{m}_lo": diff.mean()-h,
                        f"{m}_hi": diff.mean()+h})
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(OUT/"summary.csv", index=False)
    print(table.round(6).to_string(index=False))
    print("Streaming vs batched, 3072 predictions. Maximum absolute error", max_err)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if "fit" in sys.argv:
        fit()
    if "test" in sys.argv:
        evaluate()
