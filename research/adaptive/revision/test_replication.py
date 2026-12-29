"""Check the fitted grid, archive and numerical invariants of the new study."""
from hashlib import sha256
from itertools import product
import csv
import json
import unittest

import numpy as np

from ..data import alphas, caps, bits, dev, sample, seeds as original
from ..model import AdaptiveSDA, calibration_weights, load_policy, read, store
from ..train import PROFILES, fit_null, gram, temp_choices
from . import BLOCKS, METHODS, RESULTS, SEEDS
from .report import validate_plans


class Replication(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(list(map(len, BLOCKS)), [64, 64])
        self.assertEqual(len(set(SEEDS)), 128)
        self.assertTrue(set(SEEDS).isdisjoint((*dev, *original, *range(8300000,8300128))))

    def test_simplex_rounding(self):
        rng = np.random.default_rng(906)
        # The ideal weights sit on the sloped boundary of the simplex.
        a, f = rng.normal(size=(2, 2100, 16))
        for w in (.1, .25, .615, .98, 1.-1e-9):
            moments = gram(a, f, w*a+(1-w)*f, np.arange(len(a)) % 28)
            _, weights = fit_null(moments)
            rounded = np.array(weights)
            self.assertTrue(np.all(rounded.sum(axis=1) <= 1))
            np.testing.assert_array_equal(rounded, rounded.astype(np.float32))

    def test_all_policies(self):
        data = (RESULTS / 'policies.json').read_bytes()
        self.assertEqual((RESULTS / 'frozen.sha256').read_text().split(),
                         [sha256(data).hexdigest(), 'policies.json'])
        plans = validate_plans(json.loads(data))
        self.assertEqual(len(plans), 720)
        self.assertEqual(temp_choices(False), (24., 32., 40., 64.))
        for method, cap, b, profile in product(METHODS, caps, bits, PROFILES):
            p = plans[method, cap, b, profile]
            self.assertEqual(bool(p['window']), 'W' in method or method in ('KV', 'FIX'))
            self.assertEqual(p['mode'] == 'null', 'N' in method or method in ('KV', 'FIX'))
            if p['mode'] != 'nearest':
                self.assertIn(p['temperature'], temp_choices(profile == 'teacher'))
            if p['mode'] == 'null':
                coefs = calibration_weights(p)
                self.assertEqual(coefs.nbytes, 224)
                np.testing.assert_array_equal(coefs, p['weights'])
                self.assertTrue(np.all(coefs.min(1) <= 1-coefs.max(1)))

    def test_selection(self):
        # Replay the development minimum independently of train_one.
        with (RESULTS / 'selection.csv').open(newline='') as f:
            groups = {}
            for row in csv.DictReader(f):
                key = int(row['cap']), int(row['bits']), row['profile']
                groups.setdefault(key, []).append(row)
        self.assertEqual(len(groups), 72)
        for p in json.loads((RESULTS / 'policies.json').read_text()):
            m = p['method']
            if m == 'FIX':
                continue  # copied from WDN, checked by validate_plans
            rows = groups[p['cap'], p['bits'], p['profile']]
            if m == 'KV':
                eligible = [r for r in rows if int(r['window']) and not int(r['state_bytes'])
                            and r['mode'] == 'null']
            else:
                eligible = [r for r in rows if bool(int(r['window'])) == ('W' in m)
                            and (r['state'] != 'True') == ('D' in m)
                            and (r['mode'] == 'null') == ('N' in m)]
            best = min((float(r['dev_mse']), int(r['bytes']), -int(r['d'])) for r in eligible)
            self.assertEqual(best, (p['dev_mse'], p['bytes'], -p['d']))

    def test_batch_and_streams(self):
        seed = SEEDS[3]
        k, v, j, q, _, _ = sample(seed, alphas[1])
        for b, method in product(bits, ('B', 'WDN', 'FIX', 'KV')):
            p = load_policy(8, b, method=method)
            bank = AdaptiveSDA(p, seed=[seed, 203, 512])
            for start in range(0, 512, 37):
                bank.extend(k[start:start+37], v[start:start+37])
            buf = store(p, k, v, j)
            np.testing.assert_array_equal(bank.snapshot(), buf)
            self.assertLessEqual(buf.nbytes, bank.bank.allocated_bytes)
            self.assertLessEqual(bank.bank.allocated_bytes, 8192)
            out = read(p, buf, q[:131])
            for i in (0, 5, 62, 64, 127, 130):
                np.testing.assert_array_equal(out[i], read(p, buf, q[i:i+1])[0])


if __name__ == '__main__':
    unittest.main()
