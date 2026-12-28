"""Replay 56 held-out block schedules without fitting a new readout.

Run python periods.py from research/sda_v3. Uses the PR 15 audit seeds.
Positive differences mean that switching has greater MSE than uniform.
"""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import t

if __package__:
    from . import switching_study as study
else:
    import switching_study as study

SEEDS = range(3110000, 3110032)
PAIRS = ((0, 3), (3, 0), (0, 2), (2, 0), (1, 3), (3, 1), (2, 3), (3, 2))
PERIODS = (1, 2, 4, 8, 16, 32, 64)
CONDITIONS = [(a, b, w) for a, b in PAIRS for w in PERIODS]
GROUP = ["sigma_a", "sigma_b", "block_length"]
MODES = list(study.MODES)


def evaluate():
    if set(SEEDS).intersection(study.DEV) or set(SEEDS).intersection(study.TEST):
        raise ValueError("Period evaluation seeds overlap switching study")
    pos = np.arange(study.Q)
    levels = np.array([np.where((pos // w) % 2 == 0, a, b) for a, b, w in CONDITIONS])
    rows = []
    for seed in SEEDS:
        for alpha in (0., .8):
            mem, q, target = study.sample(128, alpha, seed)
            # First four rows are the constant schedules, one per level.
            # Select the same query positions and noise directions for every reader.
            _, loge, mass, output = study.features(mem, q, seed)
            evidence = loge[levels, pos]
            weights = mass[levels, pos]
            vectors = output[levels, pos]
            switching = study.switching_prior(evidence, study.HAZARDS)
            if seed == SEEDS.start:
                np.testing.assert_array_equal(
                    switching[:, :64], study.switching_prior(evidence[:, :64], study.HAZARDS))
            priors = [np.full_like(switching, .25), study.adaptive_prior(evidence), switching]
            pred = np.stack([study.predictions(pi, weights, vectors) for pi in priors])
            errors = ((pred - target)**2).mean(axis=(-2, -1))
            for i, (a, b, w) in enumerate(CONDITIONS):
                rows.append([study.LEVELS[a], study.LEVELS[b], w, seed, alpha, *errors[:, i]])
    df = pd.DataFrame(rows, columns=[*GROUP, "seed", "alpha", *MODES])
    if len(df) != 3584 or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Unexpected period result count or nonfinite output")
    return df


def summarize(df):
    # Alpha levels are paired. The independent replicates are the 32 seeds.
    paired = df.groupby([*GROUP, "seed"], as_index=False)[MODES].mean()
    paired["difference"] = paired.switching - paired.uniform
    by_schedule = paired.groupby(GROUP)
    table = by_schedule[[*MODES, "difference"]].mean()
    table["seeds"] = by_schedule.size()
    if len(table) != 56 or not (table.seeds == len(SEEDS)).all():
        raise ValueError("Unexpected number of schedules or replicates")
    se = by_schedule.difference.sem()
    dfree = len(SEEDS) - 1
    h = t.ppf(.975, dfree) * se
    table["lo"], table["hi"] = table.difference - h, table.difference + h
    table["p"] = 2*t.sf((table.difference.abs() / se).fillna(0), dfree)
    table.sort_values("p", inplace=True)
    ordered = table.p.to_numpy() * np.arange(len(table), 0, -1)
    table["holm"] = np.minimum(1., np.maximum.accumulate(ordered))
    return table.sort_index().reset_index()


if __name__ == "__main__":
    study.OUT.mkdir(exist_ok=True)
    data = evaluate()
    result = summarize(data)
    data.to_csv(study.OUT/"periods_raw.csv.gz", index=False,
                compression={"method": "gzip", "mtime": 0, "compresslevel": 4})
    result.to_csv(study.OUT/"periods.csv", index=False)
    significant = result.holm < .05
    print("Holm-adjusted results across 56 schedules")
    print("Switching worse", int((significant & (result.difference > 0)).sum()))
    print("Switching better", int((significant & (result.difference < 0)).sum()))
    print(result[(result.sigma_a == 0) & (result.sigma_b == 1.5)].to_string(index=False))
