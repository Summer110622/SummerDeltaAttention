"""Regression examples from the PR 14 numerical audit."""
import importlib.util
import json
import unittest

import numpy as np

from research.sda_v3.numerics import (
    ATOM_DISTANCE, VALUE_LIMIT, bank_id, top_matches, unit_rows,
)

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_BATCH = HAS_SCIPY and importlib.util.find_spec("pandas") is not None
if HAS_SCIPY:
    from research.sda_v3.sda_v3 import DiscardMemory
if HAS_BATCH:
    from research.sda_v3 import history, posterior, robust, study


def near_pair(reverse=False):
    k = np.random.default_rng(0).normal(size=(128, 32))
    k[:2] = 0.
    k[:2, 0] = 1.
    k[1, 1] = 1e-8
    v = np.zeros((128, 16))
    v[0], v[1] = 1., -1.
    if reverse:
        k[:2], v[:2] = k[:2][::-1], v[:2][::-1]
    return k, v


def ready(k, v):
    # Seed 6 leaves slots 0 and 1 undisturbed.
    mem = DiscardMemory(128, seed=6)
    for x, y in zip(k, v):
        mem.write(x, y)
    return mem.seal()


class SharedDecisions(unittest.TestCase):
    def test_atom_boundary_and_stable_ties(self):
        x = np.eye(32)[:3].copy()
        x[2] = x[0]
        q = unit_rows([x[0] + ATOM_DISTANCE * h * x[1]
                       for h in (.9999999, 1.0000001)])
        # Cosines alone cannot resolve the boundary.
        j, _, _, exact = top_matches(q @ x.T, q, x)
        np.testing.assert_array_equal(j, [0, 0])
        np.testing.assert_array_equal(exact, [True, False])

    def test_shortlist_beyond_two_slots_and_underflow(self):
        x = np.zeros((20, 32))
        x[:, 0] = 1.
        x[:, 1] = np.arange(20) * 1e-200
        q = x[-1:]
        with np.errstate(under="ignore"):
            scores = q @ x.T
        with np.errstate(all="raise"):
            j, _, _, exact = top_matches(scores, q, x)
        self.assertEqual(int(j[0]), 19)
        self.assertTrue(exact[0])

    def test_bank_threshold(self):
        self.assertEqual(bank_id(np.nextafter(.4, 0.)), 0.)
        self.assertEqual(bank_id(.4), .8)
        self.assertEqual(bank_id(np.nextafter(.4, 1.)), .8)


@unittest.skipUnless(HAS_SCIPY, "V3 runtime requires SciPy")
class StreamTests(unittest.TestCase):
    def test_exact_neighbour_in_both_orders_and_all_modes(self):
        for reverse in [False, True]:
            k, v = near_pair(reverse)
            mem = ready(k, v)
            for i in (0, 1):
                np.testing.assert_array_equal(mem.keys[:2] @ k[i], [1., 1.])
                # Fixed mode deliberately mixes in a little of the state.
                np.testing.assert_allclose(mem.read(k[i], "fixed"), v[i], atol=1e-8, rtol=0)
                for mode in ("uniform", "adaptive", "switching"):
                    np.testing.assert_array_equal(mem.read(k[i], mode), v[i])

    def test_signal_scaling_and_normalized_weights(self):
        k = np.zeros((128, 32))
        k[:, 0] = 1.
        k[:, 1] = np.arange(128) * 1e-4
        q = k[0].copy()
        q[1] = -1e-4
        for mag in (1e150, 1e155, 1e293, VALUE_LIMIT):
            with self.subTest(magnitude=mag), np.errstate(all="raise"):
                mem = ready(k, np.full((128, 16), mag))
                self.assertEqual(mem.rate, .6)
                self.assertTrue(np.isfinite(mem.state).all())
                for mode in ("uniform", "adaptive", "switching", "fixed"):
                    pred = mem.read(q, mode)
                    self.assertTrue(np.isfinite(pred).all())
                    np.testing.assert_allclose(pred / mag, 1., rtol=1e-8, atol=0.)

    def test_invalid_inputs_rejected_before_advancing(self):
        mem = DiscardMemory(128, seed=6)
        q = np.eye(32)[0]
        v = np.ones(16)
        for _ in range(mem.b):
            mem.write(q, v)
        rng_snapshot = mem.rng.bit_generator.state
        invalid = [np.full(16, x) for x in (np.inf, np.nan, 1e308, -1e308)]
        z = v.astype(complex)
        z.imag[0] = np.nan
        invalid += [z, np.array(list(z), dtype=object), np.ma.masked_array(v, mask=True)]
        for bad in invalid:
            with self.assertRaises(ValueError):
                mem.write(q, bad)
        for key in (q + 1j, np.zeros(32), q * np.nan):
            with self.assertRaises(ValueError):
                mem.write(key, v)
        self.assertEqual(mem.count, mem.b)
        self.assertEqual(mem.rng.bit_generator.state, rng_snapshot)
        np.testing.assert_array_equal(mem.state, 0.)
        np.testing.assert_array_equal(mem.values, 1.)

    def test_strict_underflow_mode_and_rejected_query(self):
        mem = ready(*near_pair())
        with np.errstate(all="raise"):
            for mode in ("adaptive", "switching"):
                mem.read(mem.keys[0], mode)
                self.assertTrue(np.isfinite(mem.read(np.eye(32)[2], mode)).all())
        prior = mem.switcher.prior()
        history_before = np.array(mem.log_evidence)
        for mode in ("adaptive", "switching"):
            with self.assertRaises(ValueError):
                mem.read(np.zeros(32), mode)
        np.testing.assert_array_equal(mem.log_evidence, history_before)
        np.testing.assert_array_equal(mem.switcher.prior(), prior)


@unittest.skipUnless(HAS_BATCH, "V3 batch experiments require SciPy and pandas")
class BatchTests(unittest.TestCase):
    def test_stream_and_batch_choose_same_bank_near_threshold(self):
        params = json.loads((study.OUT / 'locked.json').read_text())
        for seed in range(50):
            rng = np.random.default_rng(seed)
            k = rng.normal(size=(128, 32))
            k /= np.linalg.norm(k, axis=1, keepdims=True)
            v = k @ rng.normal(size=(32, 16))
            v *= np.sqrt(.4 / study.signal(k[:64], v[:64]))
            mem = ready(k, v)
            _, _, state, gate = study.online(k, v, 6, params)
            self.assertEqual(study.signal(k[:64], v[:64]) >= .4, mem.penalty is not None)
            self.assertEqual(mem.gate, gate)
            np.testing.assert_allclose(state, mem.state, atol=1e-12, rtol=0.)

    def test_batch_modes_share_the_same_atom(self):
        for reverse in (False, True):
            k, v = near_pair(reverse)
            mem = ready(k, v)
            q = k[:2]
            args = q, mem.keys, mem.values, mem.state, 128
            slots, _, _ = study.match(mem.keys, q, np.arange(64))
            np.testing.assert_array_equal(slots, [0, 1])
            fixed, uniform, known = posterior.outputs(*args, mem.gate, mem.scale)
            adaptive, _ = robust.robust(*args, mem.scale)
            hist, blind = history.adapt(*args, mem.scale)
            np.testing.assert_allclose(fixed, v[:2], atol=1e-8, rtol=0.)
            for out in [uniform, known[0], adaptive, hist, blind]:
                np.testing.assert_array_equal(out, v[:2])
