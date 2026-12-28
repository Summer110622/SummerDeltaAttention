"""Independent byte layout, routing and numerical checks for the CPU codec."""
import importlib.util
import shutil
import sys
import unittest
import numpy as np

from research.precision.memory import Layout, expand, features, read, store, unit


class PrecisionLayout(unittest.TestCase):
    def test_budgets(self):
        for bits, pair, state, count in [(32, 192, 2048, 74), (8, 56, 576, 282),
                                         (4, 32, 320, 502)]:
            s = Layout(512, 16384, bits, 32, 'P')
            self.assertEqual((s.pair_bytes, s.state_bytes, s.b), (pair, state, count))
            self.assertTrue(s.size <= s.cap < s.size + pair)
        with self.assertRaises(ValueError):
            Layout(512, 2048, 32, 32, 'P')
        with self.assertRaises(ValueError):
            Layout(2, 1024, 3, 16, 'K')

    def test_ties(self):
        x = np.eye(32, dtype=np.float32)[:2]
        x[1] = x[0]
        x[1, 1] = 1e-8
        self.assertEqual(features(x[1:], x)[0][0], 1)

    def test_input_checks_before_native_call(self):
        s = Layout(2, 512, 4, 16, 'K')
        k = np.ones((2, 32))
        y = np.zeros((2, 16))
        for bad in ([0, 2], [-1, 1], [0, .5], [1]):
            with self.assertRaises(ValueError):
                store(s, k, y, bad, .5)
        for bad in [np.zeros_like(k), k*float('nan'), k*1j]:
            with self.assertRaises(ValueError):
                store(s, bad, y, [0, 1], .5)


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('g++'),
                     'The precision study requires Linux and g++')
class PrecisionStorage(unittest.TestCase):
    def test_actual_nibbles_and_scale(self):
        s = Layout(2, 512, 4, 32, 'K')
        v = np.zeros((2, 16))
        v[0, :6] = [-7, 7, -1, 2, 1, -6]
        buf = store(s, np.eye(32)[:2], v, [0, 1], 0.)
        self.assertEqual(buf.nbytes, 64)
        self.assertEqual(buf[20:24].view(np.float32)[0], 1.)
        self.assertEqual(buf[24:27].tolist(), [0x79, 0x2f, 0xa1])
        np.testing.assert_array_equal(expand(s, buf)[1], v)

    def test_nested_reservoir_and_fp32_recurrence(self):
        rng = np.random.default_rng(792)
        k = rng.normal(size=(128, 32))
        v = rng.normal(size=(128, 16)).astype(np.float32)
        draws = rng.integers(0, np.arange(1, 129))
        for method in ['P', 'K']:
            s = Layout(128, 4096, 32, 32, method)
            slots = list(range(128))
            lost = []
            for i, j in enumerate(draws):
                slots[i], slots[j] = slots[j], slots[i]
                if i >= s.b:
                    lost.append(slots[i] if j < s.b else i)
            self.assertEqual(sorted(slots[:s.b]+lost), list(range(128)))
            buf = store(s, k, v, draws, .2)
            x, y, state = expand(s, buf)
            np.testing.assert_allclose(x, unit(k)[slots[:s.b]], atol=1e-7)
            np.testing.assert_array_equal(y, v[slots[:s.b]])
            ref = np.zeros((32, 16))
            if method == 'P':
                for i in lost:
                    u = k[i]/np.linalg.norm(k[i])
                    ref += .2*np.outer(u, v[i]-u @ ref)
            np.testing.assert_allclose(state, ref, rtol=0., atol=7e-7)

    def test_integer_requantization_between_events(self):
        for bits in (4, 8):
            s = Layout(8, 512 if bits == 4 else 912, bits, 32, 'P')
            k = np.eye(32)[:8]
            y = np.ones((8, 16))
            y[-1] = .125
            buf = store(s, k, y, np.arange(8), 1.)
            self.assertEqual(buf.nbytes, s.size)
            state = expand(s, buf)[2]
            limit = (1 << (bits-1))-1
            # The guard may shrink the common scale. The two signed codes
            # retain the original ratio even when the scale is corrected.
            np.testing.assert_allclose(state[7]/state[6], np.rint(.125*limit)/limit)
            np.testing.assert_array_equal(state[:6], 0.)
            self.assertTrue(np.all((state[6] > .99) & (state[6] <= 1.)))
            self.assertTrue(np.all((state.astype(float)**2).sum(0) <= 1 + .125**2))

    def test_state_matches_an_independent_packed_recurrence(self):
        rng = np.random.default_rng(41890)
        keys = rng.normal(size=(128, 32))
        values = rng.normal(size=(128, 16)).astype(np.float32)
        draws = rng.integers(0, np.arange(1, 129))
        for d in (16, 32):
            for bits in (4, 8):
                s = Layout(128, 3072, bits, d, 'P')
                limit = 2**(bits-1)-1

                def quant(x, bound=None):
                    scale = abs(x).max(axis=-1, keepdims=True)/limit
                    codes = np.rint(x/np.where(scale == 0, 1, scale))
                    if bound is not None:
                        energy = np.cumsum((codes*scale).astype(float)**2, axis=1)[:, -1]
                        over = energy*(1+2.**-46) > bound
                        factor = np.sqrt(bound[over]/energy[over])*(1-2.**-21)
                        scale[over, 0] *= factor.astype(np.float32)
                    return codes*scale

                x, y = quant(unit(keys[:, :d])), quant(values)
                slots = np.arange(128)
                state = np.zeros((16, d), np.float32)
                for i, j in enumerate(draws):
                    discarded = slots[j] if j < s.b else i
                    slots[i], slots[j] = slots[j], slots[i]
                    if i < s.b:
                        continue
                    a = x[discarded]
                    inv = np.float32(1)/np.sqrt(np.cumsum(a*a)[-1])
                    u = a*inv
                    pred = np.cumsum(state*u, axis=1)[:, -1]
                    step = np.float32(.2)*(y[discarded]-pred)
                    beta = float(np.float32(.2))
                    old = np.cumsum(state.astype(float)**2, axis=1)[:, -1]
                    bound = (old + beta/(2-beta)*y[discarded].astype(float)**2)*(1-2.**-46)
                    candidate = quant(state + step[:, None]*u, bound)
                    state = np.where(step[:, None] == 0, state, candidate)
                raw = store(s, keys, values, draws, .2)
                xx, yy, actual = expand(s, raw)
                np.testing.assert_array_equal(xx, unit(x[slots[:s.b]]))
                np.testing.assert_array_equal(yy, y[slots[:s.b]])
                np.testing.assert_array_equal(actual.T, state)

    @unittest.skipUnless(importlib.util.find_spec('pandas'), 'Requires pandas')
    def test_deployment_choice_uses_frozen_development_scores(self):
        from research.precision.policy import choose, frozen
        from research.precision.run import NS, caps, layouts, key
        for n in NS:
            for cap in caps(n):
                s = choose(n, cap)
                scores = [frozen()[key(i)]['dev_mse'] for i in layouts(n) if i.cap == cap]
                self.assertEqual(frozen()[key(s)]['dev_mse'], min(scores))
        with self.assertRaises(ValueError):
            choose(512, 9999)

    def test_previously_unstable_integer_recurrence_is_bounded(self):
        s = Layout(2048, 32768, 4, 32, 'P')
        k, v = np.zeros((s.n, 32)), np.zeros((s.n, 16))
        k[:, 0] = 1.
        k[s.b, 1:21], k[s.b+1:, 1:21] = 4/7, -1/7
        v[s.b] = 1e10
        raw = store(s, k, v, np.arange(s.n), .2)
        actual = expand(s, raw)[2].astype(float)
        norms = np.linalg.norm(actual, axis=0)
        self.assertTrue(np.all((norms > 0) & (norms <= 2.01e9)))

    @unittest.skipUnless(importlib.util.find_spec('pandas'), 'Requires pandas')
    def test_policies_and_direct_replay(self):
        import json
        from research.precision.run import (OUT, checksums, data, evaluate, key,
                                            layouts, NOISE, DEV, TEST)
        self.assertEqual(checksums(), json.loads((OUT/'freeze.json').read_text()))
        self.assertFalse(set(DEV) & (set(TEST['A']) | set(TEST['B'])))
        self.assertFalse(set(TEST['A']) & set(TEST['B']))
        policies = json.loads((OUT/'policy.json').read_text())
        inputs = data(7927, 128, .8, NOISE)
        k, v, j, q, target = inputs
        for s in layouts(128):
            policy = policies[key(s)]
            p = policy['tuned']
            payload = store(s, k, v, j, p['beta'])
            direct = read(s, payload, q, p)
            loss = np.mean((direct-target).reshape(4, -1)**2, axis=1)
            used, errors = evaluate(s, inputs, policy)
            self.assertEqual(used, s.size)
            np.testing.assert_allclose(errors[:, 2], loss, rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
