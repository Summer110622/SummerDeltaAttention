"""Common FP64 decisions for the streamed V3 reference and the batch experiments."""
import numpy as np

# Leaves headroom for state updates and the fit (at most 2048 records).
VALUE_LIMIT = 1e300
ATOM_DISTANCE = np.sqrt(2e-12)


def real_array(x):
    """Do not silently discard masks, imaginary components or overflowing casts."""
    # Object arrays can contain NumPy complex scalars even when iscomplexobj
    # is false. Reject non-numeric dtypes before the potentially lossy cast.
    if np.ma.is_masked(x) or np.asarray(x).dtype.kind not in "iuf":
        raise ValueError("Expected real, unmasked numeric data")
    try:
        with np.errstate(over="raise", invalid="raise"):
            a = np.asarray(x, dtype=np.float64, order="C")
    except (FloatingPointError, OverflowError, TypeError) as exc:
        raise ValueError("Expected real FP64 data") from exc
    if not np.isfinite(a).all():
        raise ValueError("Expected finite FP64 data")
    return a


def unit_rows(x):
    """Normalize real rows in a common reduction order, including a single row."""
    x = real_array(x)
    scale = np.max(np.abs(x), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("A key or query must be nonzero")
    with np.errstate(under="ignore"):
        z = x / scale
        return z / np.sqrt(np.sum(z * z, axis=1, keepdims=True))


def _dyadic_rows(x):
    """Return integer rows and their common power-of-two denominator."""
    rows = [[float(a).as_integer_ratio() for a in row] for row in x]
    den = max(d for row in rows for _, d in row)
    return [[a * (den // d) for a, d in row] for row in rows], den


def _off_diagonal_signal(x, y):
    """Sum ordered cross-record terms exactly for the given binary inputs.

    At row t the accumulator stores the sum of previous outer products.
    Twice its dot with the new product counts both orders and no self term.
    This exceptional path uses integer arithmetic and one final rounding.
    """
    n, d = x.shape
    p = y.shape[1]
    keys, kd = _dyadic_rows(x)
    values, vd = _dyadic_rows(y)
    accum = [[0] * p for _ in range(d)]
    cross = 0
    for key, val in zip(keys, values):
        for a, row in zip(key, accum):
            if not a:
                continue
            for j, b in enumerate(val):
                if b:
                    ab = a * b
                    cross += row[j] * ab
                    row[j] += ab
    num = 2 * d * cross
    den = p * n * (n - 1) * (kd * vd) ** 2
    bound = np.finfo(float).max
    if abs(num) > int(bound) * den:
        return float(bound if num > 0 else -bound)
    return num / den


def signal_of_units(x, y, *, threshold=.4):
    """Estimate shared signal from normalized keys. Saturate out-of-range estimates."""
    x, y = real_array(x), real_array(y)
    if x.ndim != 2 or y.ndim != 2 or not x.shape[1] or not y.shape[1]:
        raise ValueError("Expected two nonempty matrices")
    n, d = x.shape
    p = y.shape[1]
    if n < 2 or len(y) != n:
        raise ValueError("At least two paired rows are required")
    maximum = np.max(np.abs(y))
    if maximum > VALUE_LIMIT:
        raise ValueError(f"Value magnitude exceeds {VALUE_LIMIT:g}")
    if maximum == 0:
        return 0.
    # Terms are quadratic in y. Rescale before squaring if the reduction can
    # overflow. The selector only compares the final estimate with 0.4.
    scale = maximum if maximum > 1e140 else 1.
    with np.errstate(under="ignore"):
        v = y / scale
        diagonal = np.sum((x*x).sum(1) * (v*v).sum(1))
        off = np.sum((x.T @ v) ** 2) - diagonal
        # Cauchy bounds the squared total by n times the diagonal. Use
        # this scale as a conservative cancellation trigger, including the
        # vicinity of the FP64 bank threshold. It is not an error certificate.
        guard = 16 * np.finfo(float).eps * max(n, d, p) * n * diagonal
        threshold = threshold * p * n * (n - 1) / d / scale / scale
        if abs(off) <= guard or abs(off - threshold) <= guard:
            return _off_diagonal_signal(x, y)
        estimate = float(d * off / (p * n * (n - 1)))
        bound = np.finfo(float).max
        if abs(estimate) >= bound / scale / scale:
            return float(np.copysign(bound, estimate))
        return float(estimate * scale * scale)


def bank_id(estimate):
    return .8 if estimate >= .4 else 0.


def _distances(delta):
    # Direct chords distinguish two directions even when both dots round to 1.
    # Scaling also avoids collapsing a nonzero 1e-200 chord into a zero norm.
    with np.errstate(under="ignore"):
        scale = np.max(np.abs(delta), axis=1)
        u = delta / np.where(scale > 0, scale, 1.)[:, None]
        return scale * np.sqrt(np.sum(u * u, axis=1))


def top_matches(scores, q, x):
    """Top slot, cosine, gap and atom mask for unit queries and >=2 unit keys.

    Dot products shortlist near matches. Rerank close competitors by direct
    chord distance and use storage order only when distances also tie.
    """
    j = scores.argmax(axis=1)
    top = np.partition(scores, -2, axis=1)[:, -2:]
    best = top[:, 1].copy()
    gap = best - top[:, 0]
    near = best >= 1 - 1e-8
    exact = np.zeros(len(q), dtype=bool)
    # A GEMM and a single GEMV can round a near tie differently even
    # far from cosine 1. Resolve ambiguous dots in a fixed exact order.
    guard = 64 * x.shape[1] * np.finfo(float).eps
    for i in np.flatnonzero(~near & (gap <= guard)):
        slots = np.flatnonzero(scores[i] >= best[i] - 2 * guard)
        keys, kd = _dyadic_rows(x[slots])
        (query,), qd = _dyadic_rows(q[i:i+1])
        dots = [sum(a*b for a, b in zip(query, key)) for key in keys]
        a, b = sorted(range(len(slots)), key=dots.__getitem__, reverse=True)[:2]
        j[i] = slots[a]
        best[i] = dots[a] / (kd * qd)
        gap[i] = (dots[a] - dots[b]) / (kd * qd)
    exact[near] = _distances(x[j[near]] - q[near]) <= ATOM_DISTANCE
    cutoff = 1 - 2e-8
    for i in np.flatnonzero(near & (top[:, 0] >= cutoff)):
        slots = np.flatnonzero(scores[i] >= cutoff)
        dist = _distances(x[slots] - q[i])
        first, second = np.argsort(dist, kind="stable")[:2]
        j[i] = slots[first]
        d1, d2 = float(dist[first]), float(dist[second])
        exact[i] = d1 <= ATOM_DISTANCE
        best[i] = 1 - .5 * d1 * d1
        gap[i] = .5 * (d2 - d1) * (d2 + d1)
    return j, best, gap, exact
