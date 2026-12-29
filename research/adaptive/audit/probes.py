"""Inspect selected WDN mixed-recall policies without modifying the archive.

Run from the repository root with one BLAS thread per process:

    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -m research.adaptive.audit.probes

The batch examples deliberately put a score near a calibration threshold.
Rounding depends on the machine and BLAS implementation. These examples
do not estimate the frequency of threshold crossings on held-out queries.
"""

import numpy as np

from research.adaptive import AdaptiveSDA, load_policy, read, store
from research.adaptive.data import sample
from research.adaptive.model import bins, decode, prepare


def compare_batches(policy, payload, query):
    """Compare the same query read alone and as the first of 32 copies."""
    predictions = []
    for size in (1, 32):
        batch = np.repeat(query, size, axis=0)
        x, _, _, _, idx, top, gap, _ = prepare(policy, payload, batch)
        group = bins(idx, top, gap, len(x), policy["window"])
        score = top + 0.25 * gap
        prediction = read(policy, payload, batch)[0]
        predictions.append(prediction)
        print(
            f"  batch={size:2d}  score={score[0]:.10f}  bin={group[0]:2d}"
            f"  prediction[0]={prediction[0]:.9g}"
        )
    delta = predictions[0] - predictions[1]
    print(
        f"  max absolute difference={np.abs(delta).max():.9g}"
        f"  mean squared difference={np.mean(delta**2):.9g}"
    )


def probe_nearby_keys():
    """Place two nearly equal keys with identical values in the window."""
    policy = load_policy(3, 32)
    keys = np.random.default_rng(14).normal(size=(512, 32))
    keys[-2] = keys[-1]
    keys[-2, 0] += 5e-4
    values = np.zeros((512, 16))
    values[-2:] = 1
    writer = AdaptiveSDA(policy, seed=17)
    writer.extend(keys, values)
    payload = writer.snapshot()
    _, (stored, _, _) = decode(policy, payload)
    distance = np.linalg.norm(stored[-2] - stored[-1])
    print(f"3 KiB FP32 | distance between final stored keys={distance:.9g}")
    compare_batches(policy, payload, keys[-1:])


def probe_boundary(policy, keys, values, draws):
    """Construct a query near the 0.65 boundary for this particular archive."""
    payload = store(policy, keys, values, draws)
    _, (stored, _, _) = decode(policy, payload)
    direction = stored[0].astype(np.float64)
    offset = np.random.default_rng(1).standard_normal(32)
    offset -= direction.dot(offset) * direction
    offset /= np.linalg.norm(offset)
    r = 0.5979252057562234
    query = r * direction + np.sqrt(1 - r * r) * offset
    print("8 KiB INT4 | constructed query near 0.65")
    compare_batches(policy, payload, query[None])


def probe_retry(policy, keys, values, queries):
    """Give both writers identical valid records, with one rejected attempt."""
    clean = AdaptiveSDA(policy, seed=17)
    retry = AdaptiveSDA(policy, seed=17)
    for writer in (clean, retry):
        writer.extend(keys[:100], values[:100])
    try:
        retry.append(keys[100], np.zeros(17))
    except ValueError:
        if len(retry.bank) != 100:
            raise AssertionError("A rejected value changed the record count")
    else:
        raise AssertionError("A 17-coordinate value was accepted")
    for writer in (clean, retry):
        writer.extend(keys[100:], values[100:])
    before, after = clean.snapshot(), retry.snapshot()
    changed = np.count_nonzero(before != after)
    delta = clean.read(queries) - retry.read(queries)
    print(
        f"8 KiB INT4 | retry after rejected write  changed bytes={changed}/{before.nbytes}"
        f"  max absolute difference={np.abs(delta).max():.9g}"
    )


def probe_missing_mass():
    """Measure the fitted mass 1-a when the archive retains every record."""
    policy = load_policy(32, 8)
    keys, values, draws, queries, _, _ = sample(6_100_000, 0.0)
    payload = store(policy, keys, values, draws)
    # Mixed recall uses 384 uniform queries followed by 384 recent queries.
    x, _, _, _, idx, top, gap, _ = prepare(policy, payload, queries[:768])
    if len(x) != len(keys):
        raise AssertionError("This probe requires an archive that retains every record")
    group = bins(idx, top, gap, len(x), policy["window"])
    mass = 1.0 - np.asarray(policy["weights"])[group, 0]
    print(
        f"32 KiB INT8 | retained={len(x)}/{len(keys)}"
        f"  positive 1-a={np.count_nonzero(mass > 0)}/{len(mass)}"
        f"  max 1-a={mass.max():.9g}"
    )


def main():
    print(f"NumPy {np.__version__} | WDN mixed recall")
    probe_nearby_keys()
    policy = load_policy(8, 4)
    keys, values, draws, queries, _, _ = sample(6_100_000, 0.8)
    probe_boundary(policy, keys, values, draws)
    probe_retry(policy, keys, values, queries)
    probe_missing_mass()


if __name__ == "__main__":
    main()
