import unittest
from unittest.mock import patch

import numpy as np

from summer_delta_attention import SafeSDA, causal_attention_mass


class TestSafeSDA(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(173)
        self.k = self.rng.normal(size=(2, 20, 4)).astype("f")
        self.v = self.rng.normal(size=(2, 20, 3)).astype("f")
        self.q = self.rng.normal(size=(6, 20, 4)).astype("f")

    def cache(self, **kwargs):
        args = dict(gate="adaptive", budget_bytes=4*3*4 + 6*(4+3)*4, recent_window=2)
        args.update(kwargs)
        return SafeSDA.from_prefix(self.k, self.v, self.q, **args)


    def test_exact_until_discard_and_transaction(self):
        x = np.ones((1, 1))
        empty = x[:, :0, None]
        for mode in ("fixed", "adaptive"):
            c = SafeSDA(empty, empty, empty, budget_bytes=20, gate=mode)
            for _ in range(2):
                out, info = c.step(x, x, x, details=True)
                np.testing.assert_array_equal(out, x)
                np.testing.assert_array_equal(info["gate"], 0)
                self.assertEqual(c.discarded_count, 0)
            with patch.object(SafeSDA, "read", side_effect=FloatingPointError):
                with self.assertRaises(FloatingPointError):
                    c.step(x, -x, -x)
            self.assertEqual(c.discarded_count, 0)
            np.testing.assert_array_equal(c.archive()[1], 1)
            np.testing.assert_array_equal(c.delta_state(), 0)
            _, info = c.step(x, x, x, details=True)
            self.assertEqual(c.discarded_count, 1)
            self.assertEqual(info["gate"][0], .25 if mode == "adaptive" else 1.)

    def test_gate_per_query_and_prefix_rejection(self):
        with self.assertRaises(ValueError):
            self.cache(gate="invalid")
        c, fixed = self.cache(gate="adaptive"), self.cache(gate="fixed")
        q = self.q[:, -1]
        _, info = c.read(q, details=True)
        _, baseline = fixed.read(q, details=True)
        self.assertEqual(c.discarded_count, 15)
        for h in range(6):
            scores = c.archive()[0][h//3].astype(float) @ q[h] / 2
            expected = 1 - 1 / np.exp(scores-scores.max()).sum()
            self.assertAlmostEqual(info["gate"][h], expected)
            np.testing.assert_allclose(info["correction"][h], expected*baseline["correction"][h])

    def test_causal_mass_matches_independent_scalar(self):
        mass = causal_attention_mass(self.k, self.q, observation_window=7)
        expected = np.zeros_like(mass)
        for g in range(2):
            for h in range(3*g, 3*g+3):
                for t in range(13, 20):
                    z = self.k[g, :t+1].astype("d") @ self.q[h, t].astype("d") / 2
                    e = np.exp(z-z.max())
                    expected[g, :t+1] += e/e.sum()
        np.testing.assert_allclose(mass, expected, atol=1e-12)
        np.testing.assert_allclose(mass.sum(axis=1), [21, 21])

    def test_prefix_uses_only_supplied_suffix_and_stable_ties(self):
        a = self.cache()
        b = SafeSDA.from_prefix(self.k, self.v, self.q[:, -16:], budget_bytes=a.budget_bytes, recent_window=2)
        np.testing.assert_array_equal(a.archive()[0], b.archive()[0])
        q = np.zeros_like(self.q)
        c = SafeSDA.from_prefix(self.k, self.v, q, budget_bytes=a.budget_bytes, recent_window=2)
        # Uniform past weights are highest for the earliest keys, ties stable.
        np.testing.assert_array_equal(c.archive()[0], self.k[:, [0, 1, 2, 18, 19]])

    def test_rejected_only_and_rolling_eviction(self):
        c = self.cache()
        k, v = c.archive()
        self.assertEqual(c.retained_count, 5)
        mass = causal_attention_mass(self.k, self.q)
        expected = np.zeros((2, 4, 3), dtype="f")
        for g in range(2):
            old = np.sort(np.argsort(-mass[g, :18], kind="stable")[:3])
            keep = np.r_[old, 18, 19]
            np.testing.assert_array_equal(k[g], self.k[g, keep])
            for t in range(20):
                if t not in keep:
                    xn = self.k[g, t].astype("d")
                    xn /= np.linalg.norm(xn)
                    s = expected[g].astype("d")
                    expected[g] = s + .2*np.outer(xn, self.v[g, t]-xn@s)
        np.testing.assert_allclose(c.delta_state(), expected, atol=2e-7)
        k1 = self.rng.normal(size=(2,4)); v1 = self.rng.normal(size=(2,3))
        c.step(self.q[:,-1], k1, v1)
        np.testing.assert_array_equal(c.delta_state(), expected)
        c.step(self.q[:,-1], k1, v1)
        for g in range(2):
            xn = self.k[g,18].astype("d")
            xn /= np.linalg.norm(xn)
            s = expected[g].astype("d")
            expected[g] = s + .2*np.outer(xn, self.v[g,18]-xn@s)
        np.testing.assert_allclose(c.delta_state(), expected, atol=2e-7)
        np.testing.assert_array_equal(c.archive()[0][:,:3], k[:,:3])
        self.assertEqual(c.payload_bytes_per_head, c.budget_bytes)

    def test_ridge_and_trust_region_independent_equation(self):
        c = self.cache(gate="fixed")
        qo = self.q[:, -1].astype("d")
        output, info = c.read(qo, details=True)
        k, v = c.archive()
        state = c.delta_state()
        for h in range(6):
            g = h//3
            x, y = k[g].astype("d"), v[g].astype("d")
            z = x@qo[h]/2
            e = np.exp(z-z.max())
            base = (e/e.sum())@y
            xn = x/np.linalg.norm(x,axis=1,keepdims=True)
            r = np.linalg.solve(xn.T@xn+32*np.eye(4), xn.T@y+32*state[g])
            residual = .1*(qo[h]/np.linalg.norm(qo[h])@r-base)
            residual *= min(1, .1*np.linalg.norm(base)/max(1e-12,np.linalg.norm(residual)))
            np.testing.assert_allclose(output[h], base+residual, atol=1e-7)
        self.assertFalse(info["fallback"].any())
        self.assertTrue(np.all(np.linalg.norm(info["correction"],axis=-1) <= .1*np.linalg.norm(info["base"],axis=-1)+1e-12))

    def test_matched_control_and_same_byte_control(self):
        c = self.cache()
        no_delta = self.cache(delta_enabled=False, archive_capacity=c.capacity)
        equal_byte = self.cache(delta_enabled=False)
        np.testing.assert_array_equal(c.archive()[0], no_delta.archive()[0])
        self.assertIsNone(no_delta.delta_state())
        self.assertGreater(equal_byte.capacity,c.capacity)
        self.assertLessEqual(equal_byte.payload_bytes_per_head,c.payload_bytes_per_head)
        _, info = c.read(self.q[:,-1],details=True)
        np.testing.assert_allclose(no_delta.read(self.q[:,-1]), info["base"], atol=1e-12)

    def test_no_delta_full_kv_parity(self):
        c = self.cache(delta_enabled=False, budget_bytes=25*28)
        query = self.q[:,-1]
        out = c.step(query, self.k[:,0],self.v[:,0])
        for h in range(6):
            g = h//3
            k = np.vstack([self.k[g],self.k[g,0]]).astype("d")
            v = np.vstack([self.v[g],self.v[g,0]]).astype("d")
            z = k@query[h].astype("d")/2
            e = np.exp(z-z.max())
            np.testing.assert_allclose(out[h],(e/e.sum())@v,atol=1e-12)

    def test_long_stream_budget_and_fp16(self):
        c = self.cache(budget_bytes=4*3*4+6*14, storage_dtype=np.float16)
        for _ in range(100):
            o, info = c.step(self.rng.normal(size=(6,4)),self.rng.normal(size=(2,4)),
                             self.rng.normal(size=(2,3)),details=True)
            self.assertTrue(np.isfinite(o).all())
            self.assertLessEqual(c.payload_bytes_per_head,c.budget_bytes)
            self.assertLessEqual(c.retained_count,c.capacity)
            self.assertTrue(np.all(np.linalg.norm(info["correction"],axis=-1)<=.1*np.linalg.norm(info["base"],axis=-1)+1e-12))

    def test_empty_prefix_and_single_slot(self):
        c = SafeSDA.from_prefix(self.k[:,:0],self.v[:,:0],self.q[:,:0],budget_bytes=48+28)
        np.testing.assert_array_equal(c.read(self.q[:,-1]), np.zeros((6,3)))
        c.step(self.q[:,-1], self.k[:,0],self.v[:,0])
        c.step(self.q[:,-1], self.k[:,1],self.v[:,1])
        self.assertEqual(c.retained_count,1)
        np.testing.assert_array_equal(c.archive()[0],self.k[:,1:2])
        self.assertNotEqual(np.max(np.abs(c.delta_state())),0)

    def test_zero_base_clips_correction_to_zero(self):
        c = self.cache()
        c._values.fill(0)
        c._state.fill(1)
        output, info = c.read(self.q[:,-1],details=True)
        np.testing.assert_array_equal(output,0)
        np.testing.assert_array_equal(info["correction"],0)

    def test_solve_failure_falls_back_to_exact_archive(self):
        c = self.cache()
        with patch("numpy.linalg.solve",side_effect=np.linalg.LinAlgError):
            out,info = c.read(self.q[:,-1],details=True)
        np.testing.assert_array_equal(out,info["base"])
        self.assertTrue(info["fallback"].all())

    def test_invalid_inputs_do_not_mutate(self):
        c = self.cache()
        before = c.archive()
        state = c.delta_state()
        for k,v,q in [(self.k[:,0]*np.nan,self.v[:,0],self.q[:,-1]),
                      (self.k[:,0],self.v[:,0],self.q[:,-1]*np.inf),
                      (self.k[:,0],self.v[:,0,:2],self.q[:,-1])]:
            with self.assertRaises(ValueError):
                c.step(q,k,v)
        np.testing.assert_array_equal(c.archive()[0],before[0])
        np.testing.assert_array_equal(c.archive()[1],before[1])
        np.testing.assert_array_equal(c.delta_state(),state)

    def test_reject_invalid_options(self):
        for kwargs in [dict(budget_bytes=48),dict(mix=.11),dict(relative_clip=.11),dict(ridge=0),
                       dict(beta=-1),dict(archive_capacity=100),dict(storage_dtype="int8"),
                       dict(recent_window=0),dict(observation_window=0),dict(delta_enabled=1)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.cache(**kwargs)
        with self.assertRaises(ValueError):
            causal_attention_mass(self.k,self.q[:5])

if __name__ == "__main__":
    unittest.main()
