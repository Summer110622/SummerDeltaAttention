"""Separate the value of a delta matrix from the timing of its allocation.

Run from the repository root with
    python -m research.adaptive.audit.allocation --output /tmp/sda-allocation
Add --check to verify the archived rows and summary without fitting models.

Both differences are control MSE minus frozen WDN MSE. The KV control refits
the windowed, calibrated reader without a persistent delta matrix. The fixed
control changes only when the same matrix is reserved. For seven layouts WDN
never allocates a matrix. Their fixed_diff=0 and p=1 are placeholders in the
24-cell Holm family and do not represent measured timing effects.
"""
import argparse
from functools import partial
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path

# Spawn workers so these limits take effect before NumPy loads in each worker.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from ..data import alphas, bits, caps, dev, n, sample, seeds
from ..model import ROOT, layout, read, store
from ..stats import holm
from ..train import fit_shape

CELLS = list(product(caps, bits))
KEYS = ["cap", "bits", "seed", "alpha"]
COLUMNS = KEYS + ["wdn", "kv", "fixed_diff"]
TASKS = ("uniform", "recent")


def fit_kv(cell):
    """Use the original development grid and tie-break with state disabled."""
    cap, precision = cell
    streams = [sample(s, a) for s, a in product(dev, alphas)]
    options = []
    for width in (32, 16):
        slots = layout(n, cap * 1024, precision, width, False).b
        fits = fit_shape(cap, precision, width, False, min(64, slots - 2), streams)
        options.extend(p for p in fits if p["profile"] == "mix" and p["mode"] == "null")
    return min(options, key=lambda p: (p["dev_mse"], p["bytes"], -p["d"]))


def index_policies(rows, *, kv):
    policies = {(p["cap"], p["bits"]): p for p in rows}
    if len(rows) != len(CELLS) or set(policies) != set(CELLS):
        raise ValueError("Expected one policy per budget and precision")
    for cell, p in policies.items():
        s = layout(n, p["cap"] * 1024, p["bits"], p["d"], p["state"])
        if (p["n"] != n or p["profile"] != "mix" or p["mode"] != "null"
                or p["state"] not in (False, "auto") or (kv and p["state"] is not False)
                or (s.size, s.b, s.state_bytes) != (p["bytes"], p["retained"], p["state_bytes"])):
            raise ValueError(f"Unexpected policy or payload at {cell}")
    if not kv and sum(not p["state_bytes"] for p in rows) != 7:
        raise ValueError("Expected seven WDN cells without a switch")
    return policies


def evaluate_seed(seed, *, wdn, kv):
    rows = []
    for alpha in alphas:
        k, v, j, queries, targets, _ = sample(seed, alpha)

        def loss(policy):
            # Preserve the original query batch shape. Score only uniform
            # and recent queries, each with 128 positions at 3 noise levels.
            buf = store(policy, k, v, j)
            pred = read(policy, buf, queries)
            return np.mean((pred[:768] - targets[:768]) ** 2)

        for cell in CELLS:
            p = wdn[cell]
            baseline = loss(p)
            control = loss(kv[cell])
            fixed = loss(dict(p, state=True)) - baseline if p["state_bytes"] else 0.
            rows.append((*cell, seed, alpha, baseline, control, fixed))
    return rows


def check_replay(frame, wdn):
    """Reject missing, extra or duplicate keys before pairing any scores."""
    expected = pd.MultiIndex.from_product([caps, bits, seeds, alphas], names=KEYS)
    if list(frame.columns) != COLUMNS or len(expected) != 6144:
        raise ValueError("Unexpected replay schema or test design")
    actual = frame.set_index(KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.sort_values())
    if not np.isfinite(actual.to_numpy()).all() or (actual[["wdn", "kv"]] < 0).any().any():
        raise ValueError("Invalid replay values")
    for cell, p in wdn.items():
        if not p["state_bytes"] and (actual.loc[cell, "fixed_diff"] != 0).any():
            raise ValueError(f"Fixed-control placeholder changed at {cell}")

    archive = pd.read_csv(ROOT / "results/test.csv.gz", float_precision="round_trip")
    selected = archive[(archive.profile == "mix") & (archive.method == "WDN")
                       & archive.task.isin(TASKS)]
    reference = selected.pivot(index=KEYS, columns="task", values="mse").sort_index()
    pd.testing.assert_index_equal(reference.index, actual.index)
    values = reference.loc[:, list(TASKS)].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Incomplete WDN reference scores")
    mixed = values.mean(axis=1)
    replay = actual.wdn.to_numpy()
    np.testing.assert_allclose(replay, mixed, atol=1e-12, rtol=1e-10)
    print(f"Verified {len(mixed)} WDN scores, max absolute error {np.max(abs(replay-mixed)):.3g}")


def summarize(frame, wdn):
    # Pair within seed, averaging the two signal conditions before inference.
    paired = frame.assign(kv_diff=frame.kv - frame.wdn)
    per_seed = paired.groupby(["cap", "bits", "seed"]).mean().reset_index()
    groups = per_seed.groupby(["cap", "bits"])
    result = groups.mean()[["wdn", "kv", "kv_diff", "fixed_diff"]]
    for column in ("kv_diff", "fixed_diff"):
        p = groups[column].apply(
            lambda x: ttest_1samp(x, 0).pvalue if x.std() > 0 else 1.
        )
        result["adj_" + column] = holm(p)
    result["state"] = [wdn[cell]["state_bytes"] for cell in result.index]
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for audit outputs")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Check saved results without refitting")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out = args.output
    plans = json.loads((ROOT / "results/policies.json").read_text())
    wdn = index_policies([p for p in plans if p["profile"] == "mix" and p["method"] == "WDN"],
                         kv=False)
    rows_path = out / "ablate.csv.gz"
    policy_path = out / "kvpolicy.json"
    summary_path = out / "ablate_summary.csv"
    if args.check:
        policies = json.loads(policy_path.read_text())
        index_policies(policies, kv=True)
        pd.testing.assert_frame_equal(
            pd.DataFrame(policies).drop(columns="weights"),
            pd.read_csv(out / "policies.csv", float_precision="round_trip", keep_default_na=False),
            check_exact=True,
        )
        if not rows_path.exists():
            rows_path = out / "ablate.csv"
        frame = pd.read_csv(rows_path, float_precision="round_trip")
    else:
        with get_context("spawn").Pool(args.jobs) as pool:
            policies = pool.map(fit_kv, CELLS, chunksize=1)
            kv = index_policies(policies, kv=True)
            evaluate = partial(evaluate_seed, wdn=wdn, kv=kv)
            blocks = pool.map(evaluate, seeds, chunksize=1)
        frame = pd.DataFrame([row for block in blocks for row in block], columns=COLUMNS)
    check_replay(frame, wdn)
    summary = summarize(frame, wdn)
    if args.check:
        saved = pd.read_csv(summary_path, float_precision="round_trip")
        pd.testing.assert_frame_equal(summary, saved, check_exact=True)
    else:
        out.mkdir(parents=True, exist_ok=True)
        policy_path.write_text(json.dumps(policies, allow_nan=False))
        pd.DataFrame(policies).drop(columns="weights").to_csv(out / "policies.csv", index=False)
        frame.to_csv(rows_path, index=False, compression={"method": "gzip", "mtime": 0})
        summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
