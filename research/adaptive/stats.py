"""Paired, per-seed analysis of the adaptive SDA benchmark (no model imports)."""

from __future__ import annotations

import csv
import gzip
import json
from itertools import product
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
CAPS = (3, 4, 6, 8, 12, 16, 32, 96)
BITS = (32, 8, 4)
SEEDS = (*range(6100000, 6100064), *range(6200000, 6200064))
ALPHAS = (0.0, 0.8)
BLOCKS = {"all": slice(None), "A": slice(0, 64), "B": slice(64, 128)}
CANDIDATES = ("B", "W", "D", "N", "WD", "WN", "DN", "WDN")
CONTROLS = ("SDA", "SDA-null", "Archive-fit-ext", "KV-window", "KV-null-ridge", "Full-softmax")
MIXED = ("KV-window", "KV-null-ridge")
RECALL = ("uniform", "recent", "early")
METRICS = {
    "mix": ("mix", ("uniform", "recent")),
    "uniform": ("uniform", ("uniform",)),
    "teacher": ("teacher", ("teacher",)),
    "recent": ("mix", ("recent",)),
    "early": ("mix", ("early",)),
    "mix_uniform": ("mix", ("uniform",)),
    "uniform_recent": ("uniform", ("recent",)),
    "uniform_early": ("uniform", ("early",)),
}
CONTRASTS = (
    *(("WDN", c) for c in ("SDA", "B", "WN", "WD", "DN", "W", "D", "N",
                          "SDA-null", "Archive-fit-ext", "KV-window", "KV-null-ridge")),
    ("W", "B"), ("D", "B"), ("N", "B"),
)
KEYS = ("seed", "alpha", "cap", "bits", "method", "task", "bytes", "mse")
PRECISION_BYTES = {32: 192, 8: 56, 4: 32}


def legal_bytes(method: str, cap: int, bits: int) -> set[int]:
    """Recalculate persistent bytes from the protocol, independently of the codec."""
    limit = cap * 1024

    def width(n):
        return n * bits // 8 + (4 if bits != 32 else 0)

    if method == "Full-softmax":
        need = 512 * PRECISION_BYTES[bits]
        return {need} if need <= limit else set()
    dims = (32,) if method in {"KV-window", "KV-null-ridge", "SDA-null"} else (16, 32)
    if method in CANDIDATES and "D" in method:
        states = (False, True)
    else:
        states = (method in CANDIDATES or method in {"SDA", "SDA-null"},)
    sizes = set()
    for dim, state in product(dims, states):
        prior = 16 * width(dim) if state else 0
        pair = width(dim) + width(16)
        count = min(512, (limit - prior) // pair)
        if count >= 2:
            sizes.add(prior + count * pair)
    return sizes


def schedule(controls: bool, mixed=False):
    if mixed:
        for method, cap, bits, task in product(MIXED, CAPS, BITS, RECALL):
            yield (method, cap, bits, "mix", task), legal_bytes(method, cap, bits)
        return
    for method, cap, bits in product(CONTROLS if controls else CANDIDATES, CAPS, BITS):
        legal = legal_bytes(method, cap, bits)
        if not legal:
            continue
        for profile in (("control",) if controls else ("mix", "uniform", "teacher")):
            tasks = (*RECALL, "teacher") if controls else (("teacher",) if profile == "teacher" else RECALL)
            for task in tasks:
                yield (method, cap, bits, profile, task), legal


def validate_plans(path, slots, controls, mixed):
    """Use the adjacent calibration file, when provided, to narrow the legal layouts."""
    if not path.is_file():
        return
    plans = {}
    for p in json.loads(path.read_text()):
        kind = p["task"] if controls else p["profile"]
        ident = p["method"], p["cap"], p["bits"], kind
        if ident in plans or not np.isfinite(p["dev_mse"]):
            raise ValueError(f"Invalid frozen configuration {ident}")
        plans[ident] = p
    used = set()
    for key, valid in slots.items():
        method, cap, bits, profile, task = key
        kind = "mixed" if mixed else (("teacher" if task == "teacher" else "uniform")
                                       if controls else profile)
        ident = method, 0 if method == "Full-softmax" else cap, bits, kind
        if ident not in plans:
            raise ValueError(f"Missing frozen configuration {ident}")
        p = plans[ident]
        used.add(ident)
        dim = p.get("d", 32)
        if dim not in (16, 32):
            raise ValueError(f"Invalid key width {ident}")
        overhead = 4 * (bits != 32)
        width = dim * bits // 8 + overhead
        pair = width + 16 * bits // 8 + overhead
        limit = 1024 * cap
        if controls:
            state = method in ("SDA", "SDA-null")
        else:
            if p["n"] != 512 or p["state"] not in (True, False, "auto"):
                raise ValueError(f"Invalid state configuration {ident}")
            state = limit < 512 * pair if p["state"] == "auto" else p["state"]
        prior = 16 * width if state else 0
        count = min(512, (limit - prior) // pair)
        expected = prior + count * pair
        if p["bytes"] != expected or expected not in valid:
            raise ValueError(f"Invalid planned bytes {ident}")
        if not controls and (p["retained"] != count or p["state_bytes"] != prior):
            raise ValueError(f"Invalid planned retention {ident}")
        slots[key] = {expected}
    if used != set(plans):
        raise ValueError(f"Unexpected configurations in {path}")


def load(path: Path, controls: bool, mixed=False):
    """Check every expected method/cap/precision/profile/task/seed/alpha exactly once."""
    slots = dict(schedule(controls, mixed))
    plan = path.parent / ("mixed_policies.json" if mixed else "policies.json")
    validate_plans(plan, slots, controls, mixed)
    arrays = {
        key: (np.full((len(SEEDS), len(ALPHAS)), np.nan),
              np.zeros((len(SEEDS), len(ALPHAS)), dtype=np.int32))
        for key in slots
    }
    seeds = {s: i for i, s in enumerate(SEEDS)}
    alphas = {a: i for i, a in enumerate(ALPHAS)}
    required = KEYS if controls else (*KEYS, "profile")
    with gzip.open(path, "rt", newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        if len(set(header)) != len(header) or not set(required).issubset(header):
            raise ValueError(f"Missing or repeated columns in {path}: {header}")
        pos = tuple(header.index(k) for k in required)
        for line, row in enumerate(reader, start=2):
            try:
                if len(row) != len(header):
                    raise ValueError("wrong column count")
                seed, alpha, c, b, method, task, nbytes, err, *pf = (row[i] for i in pos)
                ci, bi, count, mse = int(c), int(b), int(nbytes), float(err)
                key = (method, ci, bi, "mix" if mixed else "control" if controls else pf[0], task)
                i, j = seeds[int(seed)], alphas[float(alpha)]
                values, sizes = arrays[key]
                if sizes[i, j] != 0:
                    raise ValueError("duplicate measurement")
                if not np.isfinite(mse) or mse < 0:
                    raise ValueError("nonfinite or negative MSE")
                if not 0 < count <= ci * 1024 or count not in slots[key]:
                    raise ValueError(f"invalid payload {count}, expected {slots[key]}")
                values[i, j], sizes[i, j] = mse, count
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path.name} line {line}, {row}: {exc}") from exc
    for key, (values, sizes) in arrays.items():
        if not np.isfinite(values).all():
            i, j = np.argwhere(~np.isfinite(values))[0]
            raise ValueError(f"Missing {key}, seed {SEEDS[i]}, alpha {ALPHAS[j]}")
        method, ci, bi, profile, task = key
        if task in ("early", "recent") and not np.array_equal(
                sizes, arrays[(method, ci, bi, profile, "uniform")][1]):
            raise ValueError(f"Payload changed between query positions {key}")
    print(f"{path.parent.name}/{path.name}: {len(arrays) * len(SEEDS) * len(ALPHAS)} verified rows")
    return arrays


def seed_metrics(arrays, metric):
    """Fold paired noise/position conditions into a single row per seed."""
    profile, tasks = METRICS[metric]
    result = {}
    for method, cap, bits in product((*CANDIDATES, *CONTROLS), CAPS, BITS):
        source = "control" if method in CONTROLS else profile
        if (method, cap, bits, source, tasks[0]) not in arrays:
            continue
        parts = [arrays[method, cap, bits, source, task] for task in tasks]
        mse = np.mean([v for v, _ in parts], axis=(0, 2))
        result[method, cap, bits] = (mse, parts[0][1])
    if profile == "mix" and (MIXED[0], CAPS[0], BITS[0], "mix", tasks[0]) in arrays:
        for method, cap, bits in product(MIXED, CAPS, BITS):
            parts = [arrays[method, cap, bits, "mix", task] for task in tasks]
            mse = np.mean([v for v, _ in parts], axis=(0, 2))
            result[method + "-mix", cap, bits] = (mse, parts[0][1])
    return result


def intervals(values):
    """Rows are independent conditions and columns are paired seeds."""
    n = values.shape[1]
    means = values.mean(axis=1)
    se = values.std(axis=1, ddof=1) / np.sqrt(n)
    # Averaging a non-binary decimal can introduce spurious variance in constant rows.
    constant = (np.ptp(values, axis=1) == 0)
    means[constant] = values[constant, 0]
    se[constant] = 0.
    h = t.isf(.025, n - 1) * se
    return means, means - h, means + h, se


def paired_stats(x, y):
    diff = x - y
    avg, lo, hi, se = intervals(diff)
    # Exact equality yields a point interval at 0, p=1. For a nonzero constant
    # difference we conservatively leave p=1 because its variance cannot be estimated.
    p = np.ones(len(avg))
    valid = se > 0.
    p[valid] = 2 * t.sf(np.abs(avg[valid]) / se[valid], x.shape[1] - 1)
    return avg, lo, hi, p, (diff < 0).sum(1), (diff == 0).sum(1), (diff > 0).sum(1)


def holm(p):
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * np.arange(len(p), 0, -1)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(ranked))
    return adjusted


def summarize(arrays):
    summary, paired, overview = [], [], []
    cells = list(product(CAPS, BITS))
    for metric in METRICS:
        data = seed_metrics(arrays, metric)
        for block, sl in BLOCKS.items():
            n = len(SEEDS[sl])
            means, lo, hi, _ = intervals(np.array([values[sl] for values, _ in data.values()]))
            for i, ((method, cap, bits), (_, sizes)) in enumerate(data.items()):
                summary.append((metric, cap, bits, method, block, n, sizes[sl].min(),
                                sizes[sl].max(), means[i], lo[i], hi[i]))
            mixed = [("WDN", m + "-mix") for m in MIXED if (m + "-mix", *cells[0]) in data]
            for method, comparator in (*CONTRASTS, *mixed):
                x, y = (
                    np.array([data[m, c, b][0][sl] for c, b in cells])
                    for m in (method, comparator)
                )
                m1, m2 = x.mean(1), y.mean(1)
                diff, low, high, p, wins, ties, losses = paired_stats(x, y)
                adjusted = holm(p)
                for i, (cap, bits) in enumerate(cells):
                    rel = 100 * diff[i] / m2[i] if m2[i] > 0 else ""
                    paired.append((metric, cap, bits, method, comparator, block, n,
                                   m1[i], m2[i], diff[i], low[i], high[i], p[i],
                                   adjusted[i], wins[i], ties[i], losses[i], rel))
                for b in ("all", *BITS):
                    mask = np.array([b == "all" or bit == b for _, bit in cells])
                    sig = adjusted[mask] < .05
                    overview.append((metric, method, comparator, block, b, mask.sum(),
                                    (sig & (diff[mask] < 0)).sum(),
                                    (sig & (diff[mask] > 0)).sum(), (~sig).sum(),
                                    (diff[mask] == 0).sum()))
    return summary, paired, overview


def main():
    data = load(ROOT / "controls/test.csv.gz", True)
    data.update(load(ROOT / "results/test.csv.gz", False))
    extra = ROOT / "controls/mixed.csv.gz"
    if extra.is_file():
        data.update(load(extra, True, mixed=True))
    folder = ROOT / "stats"
    folder.mkdir(exist_ok=True)
    rows = summarize(data)
    outputs = (
        ("summary", "metric cap bits method block n bytes_min bytes_max mse lo95 hi95"),
        ("paired", "metric cap bits method comparator block n mse comparator_mse diff lo95 hi95 "
                   "p holm24 wins ties losses relative_pct"),
        ("counts", "metric method comparator block bits comparisons lower higher unresolved zero_diff"),
    )
    for (name, columns), content in zip(outputs, rows):
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow(columns.split())
            out.writerows(content)
        print(f"{name}.csv: {len(content)} rows")
    for row in rows[2]:
        if row[0] in ("mix", "uniform", "teacher") and row[2] in ("SDA", "B") and row[3:5] == ("all", "all"):
            print(row[0], row[1], "vs", row[2], "lower/higher/unresolved", *row[6:9])


if __name__ == "__main__":
    main()
