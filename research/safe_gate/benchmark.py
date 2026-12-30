"""Run from repository root with python -m research.safe_gate.benchmark."""
import csv
from pathlib import Path

import numpy as np

from summer_delta_attention import SafeSDA


def trial(seed, dtype, task, kib):
    rng = np.random.default_rng(seed)
    n, steps, d = 512, 64, 32
    k, v = [rng.standard_normal((2, n+steps, d)).astype(dtype) for _ in range(2)]
    q = rng.standard_normal((6, n+steps, d)).astype(np.float32)
    if task == "copy":
        for h in range(6):
            q[h, n:] = k[h//3, rng.integers(0, n-64, steps)]

    def build(**kw):
        cache = SafeSDA(k[:, :n], v[:, :n], q[:, :n], storage_dtype=dtype,
                        budget_bytes=kib*1024, **kw)
        assert cache.payload_bytes_per_head == kib*1024
        return cache

    adaptive = build(gate="adaptive")
    fixed = build(gate="fixed")
    zero = build(gate="adaptive", beta=0.)
    pure = build(delta_enabled=False)

    def exact(i, start):
        scores = q[:, i].reshape(2, 3, d) @ k[:, start:i+1].astype(float).transpose(0, 2, 1)
        scores /= np.sqrt(d)
        w = np.exp(scores - scores.max(-1, keepdims=True))
        return ((w / w.sum(-1, keepdims=True)) @ v[:, start:i+1]).reshape(6, d)

    errors = []
    for i in range(n, n+steps):
        token = q[:, i], k[:, i], v[:, i]
        output, info = adaptive.step(*token, details=True)
        kv = pure.step(*token)
        predictions = np.stack([output, fixed.step(*token), zero.step(*token),
                                info["base"], kv, .9*kv, exact(i, i+1-pure.capacity)])
        errors.append(((predictions-exact(i, 0))**2).mean((1, 2)))
    return np.mean(errors, axis=0)


def main():
    names = ["adaptive", "fixed", "adaptive_beta0", "matched_base", "kv", "kv_x09", "sliding"]
    root = Path(__file__).parent
    with (root/"seeds.csv").open("w", newline="") as raw, (root/"means.csv").open("w", newline="") as avg:
        rows, means = [csv.writer(f, lineterminator="\n") for f in (raw, avg)]
        labels = ["dtype", "task", "KiB"]
        rows.writerow(labels + ["seed"] + names)
        means.writerow(labels + names + ["wins_vs_fixed", "wins_vs_kv", "wins_vs_beta0"])
        for dtype in (np.float32, np.float16):
            for task in ("iid", "copy"):
                for kib in (16, 40, 64):
                    config = [dtype.__name__, task, kib]
                    runs = []
                    for seed in range(10):
                        err = trial(seed, dtype, task, kib)
                        assert np.isfinite(err).all()
                        rows.writerow(config + [seed] + [f"{x:.10f}" for x in err])
                        runs.append(err)
                    data = np.array(runs)
                    wins = [int((data[:, 0] < data[:, j]).sum()) for j in (1, 4, 2)]
                    means.writerow(config + [f"{x:.8f}" for x in data.mean(0)] + wins)


if __name__ == "__main__":
    main()
