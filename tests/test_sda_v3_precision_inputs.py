"""Numerical counterexamples for the packed storage experiment."""
import shutil
import sys
import unittest

import numpy as np

from research.precision.memory import (Layout, SIGNAL_SCALE, expand, features, read,
                                       ridge, store, unit)
from research.sda_v3.numerics import signal_of_units


class SignalSelection(unittest.TestCase):
    def test_projection_uses_expected_product_of_lengths(self):
        self.assertAlmostEqual(SIGNAL_SCALE[16], .49225693660659464)
        # At 16D this statistic is .25, above the corrected threshold, but
        # below the old .4 cut. At full width keep the original threshold.
        for d in (16, 32):
            x = np.zeros((2, d), dtype=np.float32)
            x[:, 0] = 1
            y = np.zeros((2, 16), dtype=np.float32)
            y[:, 0] = .5 * np.sqrt(16/d)
            self.assertAlmostEqual(signal_of_units(x, y), .25)
            state = np.zeros((d, 16), dtype=np.float32)
            expected = ridge(x, y, state, 2.) if d == 16 else state
            np.testing.assert_array_equal(ridge(x, y, state, -2.), expected)

    def test_cancellation_in_fp32_archive(self):
        k = np.eye(32, 16, dtype=np.float32)
        k[1, :2] = [.6, .8]
        k[16:] = k[2]
        y = np.zeros((32, 16), dtype=np.float32)
        y[:2, 0] = [1e10, 1e-6]
        state = np.zeros((16, 16), dtype=np.float32)
        self.assertAlmostEqual(signal_of_units(k, y), 12.09677464)
        actual = ridge(k, y, state, -2.)
        self.assertGreater(np.linalg.norm(actual), 1e8)
        np.testing.assert_array_equal(actual, ridge(k, y, state, 2.))


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('g++'),
                     'The precision study requires Linux and g++')
class PrecisionInputs(unittest.TestCase):
    def test_fp32_exact_match_survives_in_both_orders(self):
        # Original and adjacent directions from the PR 15 audit.
        first = np.random.default_rng(123).normal(size=(33969, 32))[-1:]
        other = unit(first)
        other[0, 0] = np.nextafter(other[0, 0], np.float32(-np.inf))
        keys = np.vstack([first, other])
        values = np.ones((2, 16))
        values[1] = -1
        self.assertFalse(np.array_equal(*unit(keys)))
        layout = Layout(2, 384, 32, 32, 'K')
        params = dict(gate=(0., .75, 0.), penalty=0.)
        for order in ([0, 1], [1, 0]):
            buf = store(layout, np.asfortranarray(keys[order]), values[order], [0, 1], 0.)
            x, _, _ = expand(layout, buf)
            np.testing.assert_array_equal(unit(keys[order]), x)
            np.testing.assert_array_equal(features(unit(keys), x)[0], order)
            np.testing.assert_array_equal(read(layout, buf, keys, params), values)

    def test_masks_are_rejected_before_conversion(self):
        s = Layout(2, 512, 32, 16, 'K')
        k = np.eye(32)[:2]
        v = np.full((2, 16), 12345.)
        inputs = [k, v, np.arange(2)]
        for index in range(len(inputs)):
            bad = inputs.copy()
            bad[index] = np.ma.masked_array(bad[index], mask=True)
            with self.assertRaises(ValueError):
                store(s, *bad, 0.)
        buf = store(s, *inputs, 0.)
        with self.assertRaises(ValueError):
            expand(s, np.ma.masked_array(buf, mask=True))
        with self.assertRaises(ValueError):
            read(s, buf, np.ma.masked_array(k, mask=True), {'gate': 'soft'})
