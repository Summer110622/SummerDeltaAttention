"""Paired analysis of the two fresh holdouts. Run with --check to verify the CSVs."""

import argparse
import csv
import gzip
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd

from ..stats import ALPHAS, BITS, BLOCKS, CAPS, METRICS, holm, intervals, paired_stats
from . import METHODS, RESULTS, SEEDS

CELLS = tuple(product(CAPS, BITS))
TASKS = {"mix": ("uniform", "recent", "early"),
         "uniform": ("uniform", "recent", "early"), "teacher": ("teacher",)}
PRECISIONS = tuple((c, b, ref) for c in CAPS for b, ref in ((8, 32), (4, 32), (4, 8)))
HEADER = "seed alpha cap bits method task bytes mse profile".split()


def validate_plans(rows):
    """Independently reconstruct each packed layout, including integer scales."""
    plans = {}
    for p in rows:
        method, c, bits, profile = key = p["method"], p["cap"], p["bits"], p["profile"]
        d, state = p["d"], p["state"]
        if (key in plans or method not in METHODS or profile not in TASKS
                or (c, bits) not in CELLS or d not in (16, 32) or p["n"] != 512
                or not all(type(p[name]) is int for name in
                           ("cap", "bits", "d", "n", "retained", "state_bytes", "bytes"))
                or not np.isfinite(p["dev_mse"]) or p["dev_mse"] < 0):
            raise ValueError(f"Invalid or duplicate policy {key}")
        if ((method == "KV" and state is not False)
                or (method == "FIX" and type(state) is not bool)
                or ("D" in method and state is not False and state != "auto")
                or (method in ("B", "W", "N", "WN") and state is not True)):
            raise ValueError(f"Invalid state rule {key}")

        scale = 0 if bits == 32 else 4
        key_bytes = d * bits // 8 + scale
        pair = key_bytes + 16 * bits // 8 + scale
        limit = c * 1024
        active = 512 * pair > limit if state == "auto" else state
        matrix = 16 * key_bytes if active else 0
        retained = min(512, (limit - matrix) // pair)
        if (p["state_bytes"], p["retained"], p["bytes"]) != (
                matrix, retained, matrix + retained * pair):
            raise ValueError(f"Inconsistent packed layout {key}")
        plans[key] = p
    for m, (c, bits), profile in product(METHODS, CELLS, TASKS):
        if (m, c, bits, profile) not in plans:
            raise ValueError(f"Missing policy {(m, c, bits, profile)}")
        if m == "FIX":
            ref = plans["WDN", c, bits, profile]
            fixed = plans[m, c, bits, profile]
            expected = dict(ref, method=m, state=bool(ref["state_bytes"]), dev_mse=fixed["dev_mse"])
            if fixed != expected:
                raise ValueError(f"FIX must change only allocation timing {(c, bits, profile)}")
    return plans


def measurements(rows, plans):
    """Require exactly one value at every seed × signal × policy × query position."""
    values = {(*key, task): np.full((len(SEEDS), len(ALPHAS)), np.nan)
              for key in plans for task in TASKS[key[-1]]}
    seeds = {s: i for i, s in enumerate(SEEDS)}
    signals = {a: i for i, a in enumerate(ALPHAS)}
    for line, row in enumerate(rows, 2):
        try:
            seed, alpha, cap, bits, method, task, nbytes, mse, profile = row
            key = method, int(cap), int(bits), profile
            i, j = seeds[int(seed)], signals[float(alpha)]
            target = values[(*key, task)]
            if int(nbytes) != plans[key]["bytes"]:
                raise ValueError("payload differs from policy")
            if not np.isnan(target[i, j]):
                raise ValueError("duplicate measurement")
            error = float(mse)
            if not np.isfinite(error) or error < 0:
                raise ValueError("invalid MSE")
            target[i, j] = error
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid test row {line} {row}: {exc}") from exc
    for key, sample in values.items():
        if np.isnan(sample).any():
            i, j = np.argwhere(np.isnan(sample))[0]
            raise ValueError(f"Missing measurement {key}, seed {SEEDS[i]}, signal {ALPHAS[j]}")
    for (m, c, b, profile, task), sample in values.items():
        if m == "FIX" and not plans[m, c, b, profile]["state_bytes"]:
            if not np.array_equal(sample, values["WDN", c, b, profile, task]):
                raise ValueError(f"FIX changed output with no matrix {(c, b, profile, task)}")
    return values


def contrast(x, y):
    """One family of 24 two-sided paired tests. A negative difference favors x."""
    diff, lo, hi, p, wins, ties, losses = paired_stats(x, y)
    other = y.mean(axis=1)
    pct = np.divide(100 * diff, other, out=np.full_like(diff, np.nan), where=other > 0)
    return zip(x.mean(axis=1), other, diff, lo, hi, p, holm(p), wins, ties, losses, pct)


def summarize(values, plans):
    summary, paired, precision = [], [], []
    for metric, (profile, tasks) in METRICS.items():
        # Marginalize signal conditions and query components *within* each seed.
        scores = {m: np.array([[values[m, c, b, profile, t] for t in tasks]
                               for c, b in CELLS]).mean(axis=(1, 3)) for m in METHODS}
        for block, sl in BLOCKS.items():
            n = len(SEEDS[sl])
            x = scores["WDN"][:, sl]
            for m in METHODS:
                y = scores[m][:, sl]
                mean, lo, hi, _ = intervals(y)
                for i, (c, b) in enumerate(CELLS):
                    size = plans[m, c, b, profile]["bytes"]
                    summary.append((metric, c, b, m, block, n, size, mean[i], lo[i], hi[i]))
                if m != "WDN":
                    for (c, b), row in zip(CELLS, contrast(x, y), strict=True):
                        paired.append((metric, c, b, "WDN", m, block, n, *row))
            if metric == "mix":
                a = x[[CELLS.index((c, b)) for c, b, _ in PRECISIONS]]
                b = x[[CELLS.index((c, ref)) for c, _, ref in PRECISIONS]]
                for (c, bits, ref), row in zip(PRECISIONS, contrast(a, b), strict=True):
                    precision.append((metric, c, bits, ref, "WDN", block, n, *row))

    stats = "mse comparator_mse diff lo95 hi95 p holm24 wins ties losses relative_pct".split()
    summary = pd.DataFrame(summary, columns="metric cap bits method block n bytes mse lo95 hi95".split())
    paired = pd.DataFrame(paired, columns="metric cap bits method comparator block n".split() + stats)
    precision = pd.DataFrame(precision, columns="metric cap bits comparator_bits method block n".split() + stats)
    # The precision contrasts answer a separate question. This family contains
    # all 9 × 24 pooled WDN-vs-control comparisons for the mixed workload.
    mask = (paired.metric == "mix") & (paired.block == "all")
    paired.insert(paired.columns.get_loc("wins"), "holm_mix", np.nan)
    paired.loc[mask, "holm_mix"] = holm(paired.loc[mask, "p"])
    return {"summary": summary, "paired": paired, "precision": precision}


def report(folder, check=False):
    data = (folder / "policies.json").read_bytes()
    if (folder / "frozen.sha256").read_text().split() != [sha256(data).hexdigest(), "policies.json"]:
        raise ValueError("Policy file differs from the frozen selection")
    plans = validate_plans(json.loads(data))
    with gzip.open(folder / "test.csv.gz", "rt", newline="", encoding="utf-8") as file:
        rows = csv.reader(file, strict=True)
        if next(rows, None) != HEADER:
            raise ValueError("Unexpected test.csv.gz header")
        values = measurements(rows, plans)
    for name, frame in summarize(values, plans).items():
        path = folder / (name + ".csv")
        data = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        if check:
            if path.read_bytes() != data:
                raise ValueError(f"Stale summary: {path}")
        else:
            path.write_bytes(data)
        print(f"{path.name}: {len(frame)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    report(RESULTS, parser.parse_args().check)
