"""Quantized recurrence regressions independent of any frozen search policy."""
from itertools import combinations, islice
import shutil
import sys
import unittest

import numpy as np

from research.precision.memory import Layout, expand, read, store


def fp32_units(x):
    """Represent a binary32 number exactly in units of 2^-149."""
    numerator, denominator = float(x).as_integer_ratio()
    return (numerator << 149) // denominator


def energy(column):
    return sum(fp32_units(z)**2 for z in column)


def distinct_stream(n, a):
    codes = np.full((n, 32), -1.)
    codes[:, 0] = 7.
    codes[0, 1:] = a
    groups = islice(combinations(range(1, 32), 3), n - 1)
    for i, group in enumerate(groups, 1):
        codes[i, list(group)] = 0
    k = codes/np.linalg.norm(codes, axis=1, keepdims=True)
    v = np.zeros((n, 16))
    v[0] = 1.
    return k, v


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++"),
                     "The precision study requires Linux and g++")
class CodecEnergy(unittest.TestCase):
    def test_every_prefix_has_exact_column_bound(self):
        # Replay nested prefixes with unchanged capacity and discard order.
        # Compare integer squares, including subnormals, without any tolerance.
        rng = np.random.default_rng(9810)
        n, b = 24, 4
        keys = rng.normal(size=(n, 32))
        values = rng.normal(size=(n, 16))
        values[1::3, ::2] = 0.
        values[::5] = 0.
        values[6:9] *= 1e-41
        values[14] *= 1e8
        draws = rng.integers(0, np.arange(1, n+1))
        slots = np.arange(n)
        discarded = []
        for t, j in enumerate(draws):
            if t >= b:
                discarded.append(slots[j] if j < b else t)
            slots[t], slots[j] = slots[j], slots[t]
        for d in (16, 32):
            for bits in (4, 8, 32):
                full = Layout(n, 192*n, bits, d, "K")
                packed = store(full, keys, values, np.arange(n), 0.)
                labels = expand(full, packed)[1]
                cap = b*full.pair_bytes + 16*full.width(d)
                for beta in (0., .2, 1.):
                    num, den = float(np.float32(beta)).as_integer_ratio()
                    previous = [0]*16
                    for length, idx in enumerate(discarded, b+1):
                        s = Layout(length, cap, bits, d, "P")
                        self.assertEqual(s.b, b)
                        raw = store(s, keys[:length], values[:length], draws[:length], beta)
                        self.assertEqual(raw.nbytes, cap)
                        state = expand(s, raw)[2]
                        for j, col in enumerate(state.T):
                            current = energy(col)
                            # Multiply through by the positive denominator of
                            # beta/(2-beta). Zero decoded targets permit no gain.
                            lhs = (current - previous[j])*(2*den - num)
                            rhs = num*fp32_units(labels[idx, j])**2
                            self.assertLessEqual(lhs, rhs, (d, bits, beta, length, j))
                            previous[j] = current

    def test_distinct_int4_keys_do_not_amplify_one_write(self):
        # Without the guard, each later update rounded to the original code
        # pattern while increasing the common scale. All INT4 keys are unique.
        for n, a, beta, seed, gate, penalty in (
            (512, 4, 32/298, 3, [0., .62, .02], -2.),
            (2048, 7, .03, 46, [.5, .68, .05], 2.),
        ):
            k, v = distinct_stream(n, a)
            full = Layout(n, n*32, 4, 32, "K")
            raw = store(full, k, v, np.arange(n), 0.)
            self.assertEqual(len(np.unique(expand(full, raw)[0], axis=0)), n)
            s = Layout(n, n*16, 4, 32, "P")
            draws = np.random.default_rng([seed, 203, n]).integers(0, np.arange(1, n+1))
            raw = store(s, k, v, draws, beta)
            self.assertEqual(raw.nbytes, s.cap)
            _, y, state = expand(s, raw)
            self.assertTrue(np.all(y == 0))  # the unique nonzero record was discarded
            norms = np.linalg.norm(state.astype(float), axis=0)
            self.assertTrue(np.all((norms > 0) & (norms <= beta*1.001)))
            pred = read(s, raw, k[:1], dict(gate=gate, penalty=penalty))
            self.assertLess(np.max(abs(pred)), 1.)


if __name__ == "__main__":
    unittest.main()
