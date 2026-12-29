"""Distinct-key INT4 stress, using the two original policies without refitting.

Run from the repository root: python -m research.precision.stress [--check]
The before columns use an independent NumPy replay of the old update. The
prediction columns now record a fixed-order FP64 read of the decoded vectors.
Commit 67fed30758a9dc12269bd94095b4b740a4fa3d5a has the original, backend-
specific FP32 predictions. Both live FP32 reads are still checked on every
run. Verify the old update against an unmodified checkout of 146787d:
PYTHONPATH=/path/to/146787d python -B research/precision/stress.py --check-legacy
"""
import argparse
import csv
from itertools import combinations, islice
from math import exp, fsum, sqrt
from pathlib import Path

import numpy as np

from research.precision.memory import Layout, expand, read, store

OUT = Path(__file__).resolve().parent / 'results' / 'amplification.csv'
CASES = ((512, 4, 32/298, (0., .62, .02), -2.),
         (2048, 7, .03, (.5, .68, .05), 2.))


def stream(n, a):
    codes = np.full((n, 32), -1, dtype=np.float32)
    codes[:, 0] = 7
    codes[0, 1:] = a
    for i, group in enumerate(islice(combinations(range(1, 32), 3), n-1), 1):
        codes[i, list(group)] = 0
    k = codes.astype(float)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    v = np.zeros((n, 16))
    v[0] = 1.
    full = Layout(n, n*32, 4, 32, 'K')
    buf = store(full, k, v, np.arange(n), 0.)
    x = expand(full, buf)[0]
    if len(np.unique(x, axis=0)) != n:
        raise AssertionError('Decoded directions are not distinct')
    # Reconstruct the FP32 unit directions used by the update, before the
    # separate archive read normalization. All integer key codes are known.
    scales = buf.reshape(n, 32)[:, :4].copy().view(np.float32)
    keys = codes*scales
    keys *= np.float32(1)/np.sqrt(np.cumsum(keys*keys, axis=1)[:, -1:])
    return k, v, keys


def discarded(draws, b):
    slots = np.arange(len(draws))
    lost = []
    for i, j in enumerate(draws):
        if i >= b:
            lost.append(slots[j] if j < b else i)
        slots[i], slots[j] = slots[j], slots[i]
    return lost


def before(s, raw, directions, lost, beta):
    # All 16 value coordinates are identical. Prior to the one nonzero
    # target leaving the archive, every entry in the state remains zero.
    result = raw.copy()
    if 0 not in lost:
        result[-s.state_bytes:] = 0
        return result
    col = np.zeros(32, np.float32)
    for i in lost[lost.index(0):]:
        u = directions[i]
        pred = np.cumsum(u*col)[-1]
        col += np.float32(beta)*(np.float32(i == 0)-pred)*u
        scale = np.max(abs(col))/np.float32(7)
        codes = np.rint(col/scale).clip(-7, 7)
        col = codes*scale
    # Replace only the state in a copy. Use the identical retained records,
    # read gate and transient ridge solve for both sides of the comparison.
    state = result[-s.state_bytes:].reshape(16, 20)
    state[:, :4] = np.frombuffer(scale.tobytes(), dtype=np.uint8)
    nibble = codes.astype(np.int8).view(np.uint8) & 15
    state[:, 4:] = nibble[::2] | (nibble[1::2] << 4)
    return result


def _solve(gram, rhs):
    """Fixed-order FP64 elimination for the small positive-definite systems."""
    a = np.column_stack((gram, rhs)).astype(float)
    for i in range(len(a)):
        if not a[i, i] > 0:
            raise ArithmeticError("Nonpositive ridge pivot")
        a[i, i:] /= a[i, i]
        a[i+1:, i:] -= a[i+1:, i, None] * a[i, i:]
    solution = a[:, -1].copy()
    for i in reversed(range(len(a))):
        solution[:i] -= a[:i, i] * solution[i]
    return solution


def _ridge_pair(x, y, state, penalty):
    """Solve the reference system and the one formed by this FP32 backend."""
    # Every output column is identical. Form the FP32 RHS at its full width
    # to reproduce the live GEMM dispatch, then solve for the first column.
    identity = np.eye(x.shape[1], dtype=np.float32)
    gram32 = x.T @ x + penalty * identity
    rhs32 = (x.T @ y + penalty * state)[:, 0]
    xd = x.astype(float)
    # No BLAS reduction in the archive reference.
    gram = np.einsum('ni,nj->ij', xd, xd, optimize=False) + penalty * identity
    rhs = np.einsum('ni,n->i', xd, y[:, 0].astype(float), optimize=False)
    prior = penalty * state[:, 0].astype(float)
    rhs += prior

    # Bound rounding in the FP32 normal equations before checking the solve.
    # A product of two FP32 inputs is exact in FP64. The ridge weight is 2
    # (an exact scale). Allow n dot-product steps, the final addition, and
    # one extra FP32 step to cover the much smaller FP64 reduction error.
    nu = (len(x) + 2) * 2.**-24
    gamma = nu / (1 - nu)
    ax = abs(xd)
    gram_abs = np.einsum('ni,nj->ij', ax, ax, optimize=False) + penalty * identity
    rhs_abs = np.einsum('ni,n->i', ax, abs(y[:, 0].astype(float)), optimize=False) + abs(prior)
    if (not np.all(abs(gram32 - gram) <= gamma * gram_abs)
            or not np.all(abs(rhs32 - rhs) <= gamma * rhs_abs)):
        raise AssertionError("FP32 normal equations exceed dot-product error bounds")
    return _solve(gram, rhs), _solve(gram32, rhs32)


def measure(s, payload, query, params):
    """Archive a portable prediction and independently test the public reader."""
    x, y, state = expand(s, payload)
    live = read(s, payload, query, params)
    q = (query[0] / sqrt(fsum(query[0]**2))).astype(np.float32).astype(float)
    scores = np.einsum('ij,j->i', x.astype(float), q, optimize=False)
    best = scores.argmax()
    second = np.partition(scores, -2)[-2]
    w, tau, h = params['gate']
    gate = 1 / (1 + exp(-(scores[best] + w * (scores[best] - second) - tau) / h))
    if np.count_nonzero(y[:, 0]) > 1:
        raise AssertionError("Expected at most one nonzero target")
    if params['penalty'] < 0:
        # The cross-record signal is exactly zero with at most one nonzero
        # value row, so the adaptive policy always skips the ridge fit.
        reference = backend = state[:, 0].astype(float)
    else:
        reference, backend = _ridge_pair(x, y, state, params['penalty'])

    def predict(column):
        return gate * float(y[best, 0]) + (1 - gate) * fsum(q * column)

    expected = predict(reference)
    np.testing.assert_allclose(live, predict(backend), rtol=2e-6, atol=0)
    for limit in (100., 1e6):
        if np.any((abs(live) > limit) != (abs(expected) > limit)):
            raise AssertionError("Live and reference amplification counts differ")
    norm = sqrt(fsum(state[:, 0].astype(float)**2))
    return norm, expected, float(np.max(abs(live)))


def rows(legacy):
    for n, a, beta, gate, penalty in CASES:
        k, v, directions = stream(n, a)
        s = Layout(n, n*16, 4, 32, 'P')
        params = dict(gate=gate, penalty=penalty)
        for seed in range(64):
            draws = np.random.default_rng([seed, 203, n]).integers(0, np.arange(1, n+1))
            lost = discarded(draws, s.b)
            pos = lost.index(0) if 0 in lost else -1
            buf = store(s, k, v, draws, beta)
            reference = before(s, buf, directions, lost, beta)
            norm, pred, _ = measure(s, reference, k[:1], params)
            result = dict(n=n, seed=seed, budget_bytes=s.cap, archive=s.b,
                          beta=beta, target_discard_index=pos,
                          before_norm=norm, before_prediction=pred)
            if legacy:
                if not np.array_equal(reference, buf):
                    raise AssertionError(f'Legacy bytes differ for N={n}, seed={seed}')
            else:
                actual, out, peak = measure(s, buf, k[:1], params)
                if not (0 <= actual <= beta*1.001 and max(abs(out), peak) <= 1.001):
                    raise AssertionError(f'Unexpected amplification for N={n}, seed={seed}')
                result.update(after_norm=actual, after_prediction=out)
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Replay and check the saved CSV')
    mode.add_argument('--check-legacy', action='store_true', help='Use the old codec via PYTHONPATH')
    args = parser.parse_args()
    data = list(rows(args.check_legacy))
    if args.check or args.check_legacy:
        with OUT.open(newline='') as f:
            saved = list(csv.DictReader(f))
        if len(saved) != len(data):
            raise AssertionError('Unexpected row count')
        for fields, saved_row in zip(data, saved):
            for name, val in fields.items():
                if name.endswith(('_prediction', '_norm')):
                    np.testing.assert_allclose(val, float(saved_row[name]), rtol=2e-6, atol=0)
                elif str(val) != saved_row[name]:
                    raise AssertionError(f'Changed fixture field {name}')
        print(f'Checked {len(data)} rows')
    else:
        OUT.parent.mkdir(exist_ok=True)
        with OUT.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    for n, *_ in CASES:
        group = [r for r in data if r['n'] == n and r['target_discard_index'] >= 0]
        for col in ('before_prediction', 'after_prediction'):
            if col in group[0]:
                val = np.abs([r[col] for r in group])
                print(n, col, 'evictions', len(group), 'max', val.max(),
                      '>100', sum(val > 100), '>1e6', sum(val > 1e6))


if __name__ == '__main__':
    main()
