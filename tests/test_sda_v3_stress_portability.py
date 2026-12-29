"""Regression checks for the INT4 read with correlated decoded keys."""
import shutil
import sys
import unittest
from unittest.mock import patch

import numpy as np

from research.precision import stress


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('g++'),
                     'The precision study requires Linux and g++')
class StressReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # N=2048, seed zero produced different FP32 predictions on Haswell
        # and SkylakeX despite byte-identical states and identical policies.
        n, a, beta, gate, penalty = stress.CASES[1]
        cls.params = dict(gate=gate, penalty=penalty)
        cls.layout = stress.Layout(n, n * 16, 4, 32, 'P')
        keys, values, directions = stress.stream(n, a)
        cls.query = keys[:1]
        draws = np.random.default_rng([0, 203, n]).integers(0, np.arange(1, n + 1))
        lost = stress.discarded(draws, cls.layout.b)
        cls.guarded = stress.store(cls.layout, keys, values, draws, beta)
        cls.original = stress.before(cls.layout, cls.guarded, directions, lost, beta)

    def test_reference_matches_augmented_least_squares(self):
        # Cross-check without forming a Gram matrix. Every retained value
        # is zero in this example, so the fallback comes from the prior.
        for payload in (self.original, self.guarded):
            x, y, state = stress.expand(self.layout, payload)
            self.assertFalse(y.any())
            scale = np.sqrt(self.params['penalty'])
            design = np.vstack((x, scale * np.eye(x.shape[1])))
            target = np.r_[y[:, 0], scale * state[:, 0].astype(float)]
            oracle = np.linalg.lstsq(design, target, rcond=None)[0]
            solution, _ = stress._ridge_pair(x, y, state, self.params['penalty'])
            np.testing.assert_allclose(solution, oracle, rtol=1e-10, atol=0)

    def test_live_reader_still_checked(self):
        args = self.layout, self.guarded, self.query, self.params
        _, reference, _ = stress.measure(*args)
        np.testing.assert_allclose(reference, 0.02444147441207506, rtol=1e-10, atol=0)
        wrong = stress.read(*args)
        wrong[0, -1] *= 1.0001
        with patch.object(stress, 'read', return_value=wrong):
            with self.assertRaises(AssertionError):
                stress.measure(*args)
