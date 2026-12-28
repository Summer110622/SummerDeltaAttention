"""Regression probes for PR 15. Include rare paths outside the Gaussian tables."""
from decimal import Decimal, localcontext
from fractions import Fraction
import importlib.util
import unittest

import numpy as np

from research.sda_v3.numerics import bank_id, signal_of_units, top_matches, unit_rows
from research.sda_v3.switching import HAZARDS, SwitchingPrior

BATCH = all(importlib.util.find_spec(dep) is not None for dep in ("scipy", "pandas"))
if BATCH:
    from research.sda_v3 import posterior, switching_study as study
    from research.sda_v3.sda_v3 import DiscardMemory, _unit


def decimal_filter(loge):
    """Independent probability-domain recursion with a much larger exponent range."""
    with localcontext() as ctx:
        ctx.prec = 60
        rates = [Decimal(str(h)) for h in HAZARDS]
        mass = [[Decimal(1) / (4*len(rates))]*4 for h in rates]
        likelihoods = {z: Decimal(str(z)).exp() for z in np.unique(loge)}
        for row in loge:
            joint = [[p * likelihoods[z] for p, z in zip(v, row)] for v in mass]
            norm = sum(map(sum, joint))
            mass = [[((1-h)*p + h*sum(v)/4) / norm for p in v]
                    for v, h in zip(joint, rates)]
        return np.array([float(sum(x)) for x in zip(*mass)])


class StableSignalTests(unittest.TestCase):
    def test_large_single_record_has_zero_cross_terms(self):
        for d in (16, 32):
            for seed in (0, 7, 91):
                x = unit_rows(np.random.default_rng(seed).normal(size=(64, d)))
                v = np.zeros((64, 16))
                v[0] = 1e9
                self.assertEqual(signal_of_units(x, v), 0.)

    def test_orthogonal_outlier_preserves_ordinary_cross_terms(self):
        x = np.random.default_rng(0).normal(size=(64, 32))
        x[:3] = np.eye(32)[:3]
        x[2, :3] = [0., .6, .8]
        x = unit_rows(x)
        v = np.zeros((64, 16))
        v[1:3, 1] = 32.
        # Only rows 1 and 2 contribute to the ordered pair sum.
        reference = float(2 * Fraction(float(x[2, 1])) * 32**2 * 32 / (16*64*63))
        for mag in (1e9, 1e10, 1e100, 1e300):
            v[0, 0] = mag
            estimate = signal_of_units(x, v)
            self.assertEqual(estimate, reference)
            self.assertEqual(bank_id(estimate), .8)

    def test_ordinary_similarity_tie_independent_of_blas_rounding(self):
        q = np.eye(32)[:1]
        x = np.zeros((3, 32))
        x[:, 0] = [.8, .8, np.nextafter(.8, 1.)]
        x[:, 1] = [.6, -.6, .6]
        # All three may appear tied. The third has a one-ulp lead.
        for apparent_winner in range(3):
            scores = np.full((1, 3), .8)
            scores[0, apparent_winner] = np.nextafter(.8, 1.)
            j, score, gap, exact = top_matches(scores, q, x)
            self.assertEqual(j[0], 2)
            self.assertEqual(score[0], x[2, 0])
            self.assertEqual(gap[0], np.spacing(.8))
            self.assertFalse(exact[0])

    def test_suppressed_rate_recovers_after_regime_change(self):
        a, b = np.array([[0., -1000., -1000., -1000.], [-1000., 0., -1000., -1000.]])
        loge = np.array([a]*640 + [b, a]*160)
        filt = SwitchingPrior()
        for e in loge[:640]:
            filt.observe(e)
        self.assertTrue(np.isfinite(filt._log_mass).all())
        self.assertLess(filt._log_mass[-1].max(), -750.)
        for e in loge[640:]:
            filt.observe(e)
        expected = decimal_filter(loge)
        np.testing.assert_allclose(expected, .25, rtol=0., atol=1e-13)
        np.testing.assert_allclose(filt.prior(), expected, rtol=0., atol=1e-13)


@unittest.skipUnless(BATCH, "V3 batch experiments require SciPy and pandas")
class StableBatchTests(unittest.TestCase):
    @staticmethod
    def memory(k, v):
        m = DiscardMemory(n=128, seed=6)
        for x, y in zip(k, v):
            m.write(x, y)
        return m.seal()

    def test_appending_queries_does_not_flip_the_first_fixed_prediction(self):
        rng = np.random.default_rng(1)
        q = _unit(rng.normal(size=32))
        h = rng.normal(size=32)
        h = _unit(h-q*(q@h))
        k = rng.normal(size=(128, 32))
        k[0], k[1] = .8*q+.6*h, .8*q-.6*h
        v = np.zeros((128, 16))
        v[0], v[1] = 1., -1.
        mem = self.memory(k, v)
        ref = mem.read(q, mode="fixed")
        for size in (1, 16, 32, 128):
            qs = np.tile(_unit(q), (size, 1))
            fixed = posterior.outputs(qs, mem.keys, mem.values, mem.state,
                                      mem.n, mem.gate, mem.scale)[0]
            np.testing.assert_allclose(fixed[0], ref, rtol=0., atol=1e-13)

    def test_batch_conditionals_normalized_before_large_values(self):
        k = np.zeros((128, 32))
        k[:, 0] = 1.
        k[:, 1] = np.arange(128)*1e-4
        q = k[0].copy()
        q[1] = -1e-4
        qs = unit_rows(np.tile(q, (4*study.Q, 1)))
        for mag in (1e293, 1e300):
            mem = self.memory(k, np.full((128, 16), mag))
            with np.errstate(over="raise", invalid="raise"):
                _, loge, mass, output = study.features(mem, qs, 6)
                pi = study.switching_prior(loge, HAZARDS)
                pred = study.predictions(pi, mass, output)
            self.assertTrue(np.isfinite(pred).all())
            np.testing.assert_allclose(pred[0, 0]/mag, mem.read(q, "switching")/mag,
                                       rtol=0., atol=1e-13)

    def test_recovery_in_real_readout_and_batch(self):
        k = np.random.default_rng(2).normal(size=(128, 32))
        k[:, :2] = 0.
        a, h = np.eye(32)[:2]
        k[0] = a
        v = np.zeros((128, 16))
        v[0] = 1.
        mem = self.memory(k, v)
        b = _unit(a + .01*h)
        qs = [a]*640 + [b, a]*400
        for q in qs:
            mem.read(q, "switching")
        target = a*.599 + h*np.sqrt(1-.599**2)
        y = mem.read(target, "switching")
        np.testing.assert_allclose(y, .8526023269042147, rtol=0., atol=1e-12)
        # Generate log evidence for the two probe directions once.
        _, e, _, _ = study.features(mem, np.tile(np.array([a, b]), (2*study.Q, 1)), 6)
        seq = np.array([e[0, 0]]*640 + [e[0, 1], e[0, 0]]*400 + [e[0, 0]])
        batch = study.switching_prior(seq[None, ...], HAZARDS)[0]
        np.testing.assert_allclose(batch[-1], .25, rtol=0., atol=1e-13)
        np.testing.assert_allclose(batch[:64], study.switching_prior(seq[None, :64], HAZARDS)[0],
                                   rtol=0., atol=1e-14)
