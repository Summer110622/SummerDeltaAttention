"""Synthetic integrity and numerical tests. No benchmark data is written."""

import csv
import gzip
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats as s
import numpy as np
from scipy.stats import ttest_rel


class ComparisonTest(unittest.TestCase):
    def test_statistics(self):
        x = np.array([[0., 1., .5, .7], [2., 4., 8., 1.], [.2, .3, .2, .7]])
        y = np.array([[0., 1., .5, .7], [1., 1., 1., 1.], [.8, .5, .3, .4]])
        mean, lo, hi, p, wins, ties, losses = s.paired_stats(x, y)
        self.assertEqual((mean[0], lo[0], hi[0], p[0]), (0., 0., 0., 1.))
        np.testing.assert_array_equal(wins, [0, 0, 3])
        np.testing.assert_array_equal(ties, [4, 1, 0])
        np.testing.assert_array_equal(losses, [0, 3, 1])
        for i in (1, 2):
            result = ttest_rel(x[i], y[i])
            ci = result.confidence_interval()
            np.testing.assert_allclose([mean[i], lo[i], hi[i], p[i]],
                                       [(x[i] - y[i]).mean(), ci.low, ci.high, result.pvalue])
        np.testing.assert_allclose(s.holm([.5, .02, .001, .021]), [0.5, .06, .004, .06])

    def test_malformed(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "partial.csv.gz"
            row = [6100000, 0., 3, 32, "B", "uniform", 3008, .1, "mix"]
            for case, text in [([row, row], "duplicate"), ([row], "Missing"),
                               ([[*row[:6], 3073, .1, "mix"]], "invalid payload"),
                               ([[*row[:7], "nan", "mix"]], "nonfinite")]:
                with gzip.open(p, "wt", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([*s.KEYS, "profile"])
                    writer.writerows(case)
                with self.assertRaisesRegex(ValueError, text):
                    s.load(p, False)

    def test_full_schedule(self):
        # All fixtures are arrays in memory.
        rng = np.random.default_rng(177)
        arrays = {}
        for controls in (False, True):
            for key, valid in s.schedule(controls):
                method, _, _, _, task = key
                scale = 1 if method == "WDN" else 3
                offset = 20 if task == "recent" else 0
                values = scale + offset + rng.uniform(size=(128, 2))
                sizes = np.full((128, 2), min(valid))
                arrays[key] = (values, sizes)
        self.assertEqual(len(arrays), 24 * 8 * 7 + 126 * 4)
        for key, valid in s.schedule(True, mixed=True):
            arrays[key] = (rng.uniform(size=(128, 2)), np.full((128, 2), min(valid)))
        summary, paired, overview = s.summarize(arrays)
        self.assertEqual(len(summary), 3 * 8 * (24 * 8 + 126) + 3 * 4 * 48)
        self.assertEqual(len(paired), 3 * 8 * 15 * 24 + 3 * 4 * 48)
        self.assertEqual(len(overview), 3 * 8 * 15 * 4 + 3 * 4 * 2 * 4)
        extra = [r for r in paired if r[4].endswith("-mix")]
        self.assertEqual({r[0] for r in extra}, {"mix", "recent", "early", "mix_uniform"})
        self.assertEqual({r[4] for r in extra}, {"KV-window-mix", "KV-null-ridge-mix"})
        selected = [r for r in paired if r[0] == "mix" and r[3:6] == ("WDN", "SDA", "A")]
        self.assertEqual(len(selected), 24)
        for row in selected:
            _, cap, bits, _, _, _, n, mse, other, diff, *rest = row
            self.assertEqual(n, 64)
            value = arrays[("WDN", cap, bits, "mix", "uniform")][0][:64].mean()
            value += arrays[("WDN", cap, bits, "mix", "recent")][0][:64].mean()
            self.assertAlmostEqual(value / 2, mse)
            self.assertAlmostEqual(diff, mse - other)
            self.assertLess(rest[3], .05)
            self.assertEqual(rest[4:7], [64, 0, 0])


if __name__ == "__main__":
    unittest.main()
