"""Tests for the optional causal switching readout."""
import importlib.util
from itertools import product
import unittest

import numpy as np

from research.sda_v3.switching import SwitchingPrior


class SwitchingPriorTests(unittest.TestCase):
    def test_predictive_mass_matches_enumerated_paths(self):
        hazards = (.125, 1.)
        prior = SwitchingPrior(hazards)
        likelihoods = [[2., 3., 1., 4.], [3., 1., 2., .5], [1., 2., 2., 4.]]
        for row in likelihoods:
            prior.observe(np.log(row))
        total = np.zeros(4)
        for rate in hazards:
            for path in product(range(4), repeat=4):
                p = .25 / len(hazards)
                for t, evidence in enumerate(likelihoods):
                    p *= evidence[path[t]]
                    p *= ((1-rate)*(path[t] == path[t+1])+rate/4)
                total[path[-1]] += p
        np.testing.assert_allclose(prior.prior(), total/total.sum(), atol=1e-15)

    def test_exact_hits_and_reset(self):
        switcher = SwitchingPrior((.04,))
        switcher.observe([0., -1000., -1000., -1000.])
        np.testing.assert_allclose(switcher.prior(), [.97, .01, .01, .01])
        switcher.observe([-1000., -1000., -1000., 0.])
        np.testing.assert_allclose(switcher.prior(), [.01, .01, .01, .97])
        switcher.reset()
        np.testing.assert_allclose(switcher.prior(), .25)

    def test_invalid_inputs_preserve_mass(self):
        for rates in ((), (0.,), (1.5,), (np.nan,)):
            with self.assertRaises(ValueError):
                SwitchingPrior(rates)
        prior = SwitchingPrior()
        initial = prior.prior()
        for observation in ([0.], [0., np.nan, 0., 0.], np.ones(4, dtype=complex)):
            with self.assertRaises(ValueError):
                prior.observe(observation)
            np.testing.assert_array_equal(prior.prior(), initial)

    def test_scale_invariance_and_uniform_special_case(self):
        p = SwitchingPrior()
        q = SwitchingPrior()
        iid = SwitchingPrior((1.,))
        for row in np.random.default_rng(18).normal(size=(180, 4)):
            p.observe(row)
            q.observe(row+30.)
            iid.observe(row)
            np.testing.assert_allclose(p.prior(), q.prior(), atol=1e-12)
            np.testing.assert_allclose(iid.prior(), .25, atol=1e-14)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "DiscardMemory needs SciPy")
class SwitchingReadTests(unittest.TestCase):
    def test_reset_and_mode_isolation(self):
        from research.sda_v3.sda_v3 import DiscardMemory

        rng = np.random.default_rng(18)
        mem = DiscardMemory(n=128, seed=18)
        for _ in range(mem.n):
            mem.write(rng.normal(size=32), rng.normal(size=16))
        mem.seal()
        query = rng.normal(size=32)
        uniform = mem.read(query, mode="uniform")
        np.testing.assert_allclose(mem.read(query, mode="switching"), uniform)
        mem.reset_history()
        hit = mem.keys[1]
        np.testing.assert_array_equal(mem.read(hit, mode="switching"), mem.values[1])
        after_hit = mem.read(query, mode="switching")
        self.assertGreater(np.linalg.norm(after_hit-uniform), 1e-6)
        mem.reset_history()
        mem.read(hit, mode="adaptive")
        np.testing.assert_allclose(mem.read(query, mode="switching"), uniform)
        mem.reset_history()
        mem.read(hit, mode="switching")
        np.testing.assert_allclose(mem.read(query, mode="adaptive"), uniform)
        np.testing.assert_allclose(mem.read(query, mode="switching"), after_hit)
