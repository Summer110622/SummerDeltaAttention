"""V3 manuscript regressions. The runtime itself needs the optional SciPy dependency."""
import importlib.util
import unittest

import numpy as np

from research.sda_v3 import sda_checks


class ManuscriptTests(unittest.TestCase):
    def test_empty_gate_and_top_m(self):
        rng = np.random.default_rng(123)
        self.assertGreater(sda_checks.soft_bounds(rng)["no_valid_rows"], 0)
        result = sda_checks.top_m(rng)
        self.assertGreater(result["skipped_clusters"], 0)

    def test_inverse_and_prefix(self):
        rng = np.random.default_rng(321)
        sda_checks.inverse_bound(rng)
        result = sda_checks.causal(rng)
        self.assertLessEqual(result["max_prefix_change"], sda_checks.TOL)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "V3 runtime needs SciPy")
class DiscardMemoryTests(unittest.TestCase):
    def test_payload_routing_and_history(self):
        from research.sda_v3.sda_v3 import DiscardMemory

        memory = DiscardMemory(128, seed=9)
        rng = np.random.default_rng(42)
        keys = rng.normal(size=(128, 32))
        values = rng.normal(size=(128, 16))
        self.assertEqual(memory.payload_bytes, 28 * 1024)
        for key, value in zip(keys[:64], values[:64]):
            memory.write(key, value)
        np.testing.assert_array_equal(memory.state, 0)
        with self.assertRaises(RuntimeError):
            memory.seal()
        for key, value in zip(keys[64:], values[64:]):
            memory.write(key, value)
        memory.seal()
        with self.assertRaises(RuntimeError):
            memory.write(keys[0], values[0])
        np.testing.assert_array_equal(
            memory.read(memory.keys[0], mode="adaptive"), memory.values[0]
        )
        memory.reset_history()
        query = rng.normal(size=32)
        np.testing.assert_allclose(
            memory.read(query, mode="uniform"), memory.read(query, mode="adaptive")
        )
        for _ in range(36):
            memory.read(query, mode="adaptive")
        self.assertEqual(len(memory.log_evidence), 32)
