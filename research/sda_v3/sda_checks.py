"""Reproducible finite regression probes for the SDA correction note.

Run with Python and NumPy. Standard output is JSON. No downloads or file writes.
These checks use an independent float64 implementation, not the production code.
"""
import json
import numpy as np

SEED = 631502
TOL = 5e-11


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def soft_aggregate(q, a, b, raw_gate):
    # A wholly masked archive is represented by zero valid rows.
    if len(a) == 0:
        return 0., np.zeros_like(q), np.zeros(b.shape[1]), np.empty(0)
    logits = 7.0 * (a @ q)
    w = np.exp(logits - logits.max())
    w /= w.sum()
    return raw_gate, w @ a, w @ b, w


def soft_bounds(rng):
    # Scalar S=q=1, y=0, raw g=0.5, no valid records.
    lhs0, rhs0 = 1., (1. - .5) * 1.
    require(lhs0 > rhs0, "empty-archive witness missing")
    n = empty = 0
    worst = 0.
    for d, p in [(1, 1), (3, 5), (16, 4)]:
        for b in [0, 1, 3, 12]:
            for raw in [0., .5, 1.]:
                for _ in range(20):
                    q = unit(rng.normal(size=d))
                    s = rng.normal(size=(d, p))
                    y = rng.normal(size=p)
                    a = unit(rng.normal(size=(b, d)))
                    v = rng.normal(size=(b, p))
                    mask = rng.random(b) > .25
                    a, v = a[mask], v[mask]
                    g, am, vm, w = soft_aggregate(q, a, v, raw)
                    # Read via un-fused expression, including the empty case.
                    out = q @ s + g * (vm - am @ s)
                    lhs = np.linalg.norm(out - y)
                    rhs = (1. - g) * np.linalg.norm(q @ s - y)
                    rhs += g * (w @ (np.linalg.norm(v - y, axis=1) +
                                      np.linalg.norm(s, 2) * np.linalg.norm(a - q, axis=1)))
                    worst = max(worst, float(lhs - rhs))
                    require(lhs <= rhs + TOL, "soft bound violated")
                    empty += int(not len(v))
                    n += 1
    return dict(cases=n, no_valid_rows=empty, max_positive_violation=worst,
                empty_example=dict(lhs=lhs0, raw_rhs=rhs0, corrected_rhs=1.))


def scan_clusters(q, a, clusters, m, mode="correct"):
    # Stable ordering by score, then lowest original record ID.
    selected = []
    skipped = 0
    for ids in clusters:
        points = a[ids]
        center = points.mean(axis=0)
        radius = np.linalg.norm(points - center, axis=1).max()
        upper = float(q @ center + radius)
        if len(selected) >= m:
            cut = selected[0 if mode == "best" else m - 1][0]
            # Tiny conservative slack for these finite probes only.
            if upper < cut - TOL or (mode == "nonstrict" and upper <= cut):
                skipped += 1
                continue
        selected.extend((float(q @ a[i]), int(i)) for i in ids)
        selected.sort(key=lambda item: (-item[0], item[1]))
        selected = selected[:m]
    return [i for _, i in selected], skipped


def top_m(rng):
    q = np.array([1., 0.])
    scores = np.array([.95, .10, .90, .89])
    a = np.column_stack((scores, np.sqrt(1. - scores**2)))
    clusters = [[0, 1], [2, 3]]
    wrong, _ = scan_clusters(q, a, clusters, 2, "best")
    right, _ = scan_clusters(q, a, clusters, 2)
    require(wrong == [0, 1] and right == [0, 2], "top-m witness missing")
    # Equality case: a later cluster can win because its ID is smaller.
    equal = np.array([[0., 1.], [0., -1.]])
    tie_wrong, _ = scan_clusters(q, equal, [[1], [0]], 1, "nonstrict")
    tie_right, _ = scan_clusters(q, equal, [[1], [0]], 1)
    require(tie_wrong == [1] and tie_right == [0], "tie witness missing")
    cases = skipped = 0
    for d in [2, 8, 32]:
        for _ in range(30):
            q = unit(rng.normal(size=d))
            a = unit(rng.normal(size=(36, d)))
            a[3] = a[7]  # force a score tie
            expected = sorted(range(len(a)), key=lambda i: (-float(q @ a[i]), i))
            for size in [1, 3, 6]:
                groups = rng.permutation(len(a)).reshape(-1, size)
                for m in [1, 2, 5, 12]:
                    actual, k = scan_clusters(q, a, groups, m)
                    require(actual == expected[:m], "pruning changed top-m")
                    cases += 1
                    skipped += k
    return dict(cases=cases, skipped_clusters=skipped,
                top2_witness=dict(best_cut_ids=wrong, kth_cut_ids=right),
                tie_witness=dict(nonstrict_ids=tie_wrong, strict_ids=tie_right))


def inverse_bound(rng):
    worst = 0.
    cases = 0
    for c in [1, 2, 8, 31, 64]:
        for d in [1, 3, 32]:
            for beta in [.05, .5, 1.]:
                for pattern in ["random", "same", "almost_same", "alternating"]:
                    k = unit(rng.normal(size=(c, d)))
                    if pattern != "random":
                        k[:] = k[0].copy()
                    if pattern == "almost_same":
                        k = unit(k + 1e-6 * rng.normal(size=k.shape))
                    if pattern == "alternating":
                        k[::2] *= -1.
                    l = np.eye(c) + beta * np.tril(k @ k.T, -1)
                    smallest = np.linalg.svd(l, compute_uv=False)[-1]
                    ratio = (1. - .5 * beta) / smallest
                    worst = max(worst, float(ratio))
                    require(ratio <= 1. + TOL, "inverse bound violated")
                    cases += 1
    # Unit-key hypothesis cannot be dropped under unrestricted scaling.
    k = np.array([[2.], [2.]])
    l = np.eye(2) + np.tril(k @ k.T, -1)
    nonunit = float(1. / np.linalg.svd(l, compute_uv=False)[-1])
    require(nonunit > 2., "nonunit counterexample missing")
    return dict(cases=cases, max_inverse_norm_over_bound=worst,
                nonunit_beta1_example_norm=nonunit)


def prefix_means(k, v, q, valid, draws, capacity, post):
    # A simple causal positional reservoir. Random uniforms are sampled in
    # advance independently of all data. A masked write does not advance it.
    archive = []
    count = 0
    g, am, vm = np.zeros(len(q)), np.zeros_like(q), np.zeros_like(v)
    for i in range(len(q)):
        for phase in [True, False]:
            if phase == post and valid[i]:
                count += 1
                if count <= capacity:
                    archive.append(i)
                else:
                    j = int(draws[i] * count)
                    if j < capacity:
                        archive[j] = i
            if phase:
                raw = 1. / (1. + np.exp(-q[i, 0]))
                g[i], am[i], vm[i], _ = soft_aggregate(q[i], k[archive], v[archive], raw)
    return g[:, None], am, vm


def sequential(k, v, q, valid, beta, s0, post, means):
    g, am, vm = means
    s, out = s0.copy(), np.empty_like(v)
    for i in range(len(q)):
        before = s
        if valid[i]:
            s = s + beta * np.outer(k[i], v[i] - k[i] @ s)
        r = s if post else before
        out[i] = q[i] @ r + g[i] * (vm[i] - am[i] @ r)
    return out, s


def chunked(k, v, q, valid, beta, s0, post, means, c):
    g, am, vm = means
    z = q - g * am
    s, out = s0.copy(), np.empty_like(v)
    for i in range(0, len(q), c):
        sl = slice(i, i + c)
        a = k[sl] * valid[sl, None]
        b = v[sl] * valid[sl, None]
        l = np.eye(len(a)) + beta * np.tril(a @ a.T, -1)
        u = np.linalg.solve(l, beta * (b - a @ s))
        out[sl] = (z[sl] @ s + np.tril(z[sl] @ a.T, 0 if post else -1) @ u
                   + g[sl] * vm[sl])
        s = s + a.T @ u
    return out, s


def causal(rng):
    n, d, p, cut = 29, 8, 5, 11
    n_cases = 0
    maxima = np.zeros(3)
    for _ in range(4):
        k = unit(rng.normal(size=(n, d)))
        v = rng.normal(size=(n, p))
        q = unit(rng.normal(size=(n, d)))
        valid = rng.random(n) > .25
        valid[:2] = False
        draws = rng.random(n)
        s0 = rng.normal(size=(d, p))
        k2, v2, q2, valid2 = k.copy(), v.copy(), q.copy(), valid.copy()
        k2[cut:] = unit(rng.normal(size=k2[cut:].shape))
        v2[cut:] = 7. * rng.normal(size=v2[cut:].shape)
        q2[cut:] = unit(rng.normal(size=q2[cut:].shape))
        valid2[cut:] = ~valid2[cut:]
        for post in [False, True]:
            for cap in [0, 1, 5, 40]:
                means = prefix_means(k, v, q, valid, draws, cap, post)
                means2 = prefix_means(k2, v2, q2, valid2, draws, cap, post)
                for beta in [.05, .5, 1.]:
                    args = (k, v, q, valid, beta, s0, post, means)
                    ref, end = sequential(*args)
                    for c in [1, 4, 13, 29]:
                        y, state = chunked(*args, c)
                        alt, _ = chunked(k2, v2, q2, valid2, beta, s0, post, means2, c)
                        e = [np.max(np.abs(y - ref)), np.max(np.abs(state - end)),
                             np.max(np.abs(y[:cut] - alt[:cut]))]
                        require(max(e) <= TOL, "prefix mismatch")
                        maxima = np.maximum(maxima, e)
                        n_cases += 1
    # Scalar final-state read: beta=1, q=k=1, v=(0,t); first output changes.
    witness = []
    for t in [0., 1.]:
        a = np.ones((2, 1))
        b = np.array([[0.], [t]])
        valid = np.ones(2, dtype=bool)
        means = prefix_means(a, b, a, valid, np.zeros(2), 0, True)
        y, s = chunked(a, b, a, valid, 1., np.zeros((1, 1)), True, means, 2)
        witness.append([float(y[0, 0]), float(s[0, 0])])
    require(witness == [[0., 0.], [0., 1.]], "noncausal witness missing")
    return dict(cases=n_cases, schedules=["pre", "post"],
                max_output_error=float(maxima[0]), max_state_error=float(maxima[1]),
                max_prefix_change=float(maxima[2]), first_read_prefix_vs_final=witness)


def main():
    probes = [soft_bounds, top_m, inverse_bound, causal]
    report = dict(seed=SEED, numpy=np.__version__, tolerance=TOL)
    for f, seed in zip(probes, np.random.SeedSequence(SEED).spawn(len(probes))):
        report[f.__name__] = f(np.random.default_rng(seed))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
