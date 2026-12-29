"""Test pairing, multiplicity and data integrity without using experimental results."""
from itertools import product
import unittest

import numpy as np
from scipy.stats import ttest_rel

from research.precision.memory import Layout
from ..data import seeds as old_test, dev
from . import report as r


def policies():
    rows = []
    for m, (c, b), profile in product(r.METHODS, r.CELLS, r.TASKS):
        d = 16 if c == 3 else 32
        dynamic = "D" in m or m == "FIX"
        active = (Layout(512, c * 1024, b, d, "K").b < 512 if dynamic else m != "KV")
        state = "auto" if "D" in m else active
        layout = Layout(512, c * 1024, b, d, "P" if active else "K")
        rows.append(dict(method=m, cap=c, bits=b, profile=profile, n=512, d=d, state=state,
                         retained=layout.b, state_bytes=layout.state_bytes, bytes=layout.size,
                         dev_mse=1.0, beta=.2))
    return rows


def check_holm(rows, column):
    # Step-down values in sorted order, independently of stats.holm.
    ordered = rows.sort_values("p")
    running = 0.
    for i, (p, adj) in enumerate(zip(ordered.p, ordered[column], strict=True)):
        running = min(1., max(running, p * (len(rows) - i)))
        np.testing.assert_allclose(adj, running, rtol=1e-12, atol=0.)


class ReportTest(unittest.TestCase):
    def test_fresh_cohorts(self):
        self.assertEqual(r.SEEDS[r.BLOCKS["A"]], tuple(range(9300000, 9300064)))
        self.assertEqual(r.SEEDS[r.BLOCKS["B"]], tuple(range(9400000, 9400064)))
        self.assertEqual(len(set(r.SEEDS)), 128)
        self.assertTrue(set(r.SEEDS).isdisjoint(set(old_test) | set(dev)))

    def test_policy_layouts(self):
        rows = policies()
        self.assertEqual(len(r.validate_plans(rows)), 720)
        for bad in (rows[1:], rows + rows[:1], [dict(rows[0], bytes=3073), *rows[1:]],
                    [dict(rows[0], retained=3), *rows[1:]],
                    [dict(p, beta=.3) if p["method"] == "FIX" else p for p in rows]):
            with self.assertRaises(ValueError):
                r.validate_plans(bad)

    def test_exact_pairs(self):
        # One saturated cell, with two methods and only the teacher task.
        keys = [(m, 96, 8, "teacher") for m in ("WDN", "FIX")]
        plans = {k: {"bytes": 28672, "state_bytes": 0} for k in keys}
        rows = [[str(s), str(a), "96", "8", m, "teacher", "28672", str(i), "teacher"]
                for i, s in enumerate(r.SEEDS) for a, m in product(r.ALPHAS, ("WDN", "FIX"))]
        data = r.measurements(reversed(rows), plans)
        self.assertEqual(data["WDN", 96, 8, "teacher", "teacher"][64, 1], 64.)
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                r.measurements(invalid, plans)
        for field, value in [(0, "6100000"), (1, ".5"), (2, "32"), (3, "4"), (5, "recent"),
                             (6, "28671"), (7, "nan"), (7, "-1"), (7, "1"), (8, "mix")]:
            altered = rows[0].copy()
            altered[field] = value
            with self.assertRaises(ValueError):
                r.measurements([altered, *rows[1:]], plans)

    def test_paired_results(self):
        plans = r.validate_plans(policies())
        rng = np.random.default_rng(311)
        data = {(*key, task): rng.random((128, 2)) for key in plans for task in r.TASKS[key[-1]]}
        for key in data:
            if key[0] == "FIX" and not plans[key[:-1]]["state_bytes"]:
                data[key] = data[("WDN", *key[1:])]
        results = r.summarize(data, plans)
        methods, pairs, precision = (results[k] for k in ("summary", "paired", "precision"))
        self.assertEqual((len(methods), len(pairs), len(precision)), (5760, 5184, 72))
        pooled = pairs[(pairs.metric == "mix") & (pairs.block == "all")]
        self.assertEqual((len(pooled), pairs.holm_mix.count()), (216, 216))
        check_holm(pooled, "holm_mix")
        check_holm(pooled[pooled.comparator == "B"], "holm24")
        check_holm(precision[precision.block == "A"], "holm24")

        def mix(m, b):
            a, z = (data[m, 8, b, "mix", t] for t in ("uniform", "recent"))
            return (a[:, 0] + a[:, 1] + z[:, 0] + z[:, 1]) / 4

        mask = (pairs.metric == "mix") & (pairs.cap == 8) & (pairs.bits == 4)
        for block, sl in r.BLOCKS.items():
            x = mix("WDN", 4)[sl]
            for row, y in [
                (pairs[mask & (pairs.block == block) & (pairs.comparator == "B")].iloc[0],
                 mix("B", 4)[sl]),
                (precision[(precision.cap == 8) & (precision.bits == 4) &
                           (precision.comparator_bits == 8) & (precision.block == block)].iloc[0],
                 mix("WDN", 8)[sl]),
            ]:
                test = ttest_rel(x, y)
                self.assertEqual(row.n, len(x))
                np.testing.assert_allclose(
                    [row.mse, row.comparator_mse, row["diff"], row.lo95, row.hi95, row.p],
                    [x.mean(), y.mean(), (x-y).mean(), *test.confidence_interval(), test.pvalue])
        tied = pairs[(pairs.comparator == "FIX") & (pairs.cap == 96) & (pairs.bits == 8)]
        self.assertTrue((tied.p == 1).all() and (tied.ties == tied.n).all())


if __name__ == "__main__":
    unittest.main()
