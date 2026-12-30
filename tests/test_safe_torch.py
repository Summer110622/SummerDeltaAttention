import unittest

import numpy as np

from summer_delta_attention import SafeSDA

try:
    import torch
    from summer_delta_attention.safe_torch import SafeSDATorch, causal_attention_mass_torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "install the optional trainable extra")
class TestSafeSDATorch(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(847)
        self.k = rng.normal(size=(2,20,4)).astype("f")
        self.v = rng.normal(size=(2,20,3)).astype("f")
        self.q = rng.normal(size=(6,20,4)).astype("f")
        self.args = dict(budget_bytes=48+28*6,recent_window=2)


    def test_failed_cast_does_not_commit_and_retry_matches(self):
        empty = torch.empty(1, 0, 1)
        x = torch.ones(1, 1)
        for count in (0, 1, 2, 3):
            cache, ref = [SafeSDATorch(empty, empty, empty, budget_bytes=20) for _ in range(2)]
            for i in range(count):
                for c in (cache, ref):
                    out, info = c.step(x.half(), x, x, details=True)
                    if i < 2:
                        self.assertEqual(out.item(), 1.)
                        self.assertEqual(info["gate"].item(), 0.)
            with self.assertRaises(FloatingPointError):
                cache.step(x.half(), 2*x, 200000*x)
            self.assertEqual(cache.retained_count, ref.retained_count)
            self.assertEqual(cache.discarded_count, ref.discarded_count)
            torch.testing.assert_close(cache.archive(), ref.archive())
            torch.testing.assert_close(cache.delta_state(), ref.delta_state())
            torch.testing.assert_close(cache.step(x, x, -x), ref.step(x, x, -x))

    def test_gate_modes(self):
        args = list(map(torch.from_numpy, (self.k, self.v, self.q)))
        with self.assertRaises(ValueError):
            SafeSDATorch(*args, gate=None, **self.args)
        for mode in ("adaptive", "fixed"):
            c = SafeSDATorch(*args, gate=mode, **self.args)
            ref = SafeSDA(self.k, self.v, self.q, gate=mode, **self.args)
            _, info = c.read(args[2][:, -1], details=True)
            _, expected = ref.read(self.q[:, -1], details=True)
            np.testing.assert_allclose(info["gate"].numpy(), expected["gate"], atol=2e-6)

    def test_float32_parity_over_decode(self):
        self.args["gate"] = "adaptive"
        ref = SafeSDA.from_prefix(self.k,self.v,self.q,**self.args)
        t = SafeSDATorch.from_prefix(torch.from_numpy(self.k),torch.from_numpy(self.v),torch.from_numpy(self.q),**self.args)
        np.testing.assert_array_equal(t.archive()[0].numpy(),ref.archive()[0])
        np.testing.assert_allclose(t.delta_state().numpy(),ref.delta_state(),atol=5e-7)
        for i in range(20):
            q,k,v = self.q[:,i],self.k[:,i],self.v[:,i]
            a,info = ref.step(q,k,v,details=True)
            b,bi = t.step(torch.from_numpy(q),torch.from_numpy(k),torch.from_numpy(v),details=True)
            np.testing.assert_allclose(b.numpy(),a,rtol=2e-5,atol=2e-6)
            np.testing.assert_allclose(bi["correction"].numpy(),info["correction"],atol=1e-6)
            np.testing.assert_allclose(t.delta_state().numpy(),ref.delta_state(),atol=2e-6)
            self.assertEqual(t.payload_bytes,ref.payload_bytes)
            self.assertFalse(bi["fallback"].any())

    def test_bfloat16_and_matched_controls(self):
        K,V,Q = (torch.from_numpy(x).bfloat16() for x in (self.k,self.v,self.q))
        options = dict(budget_bytes=48+14*6,recent_window=2)
        safe = SafeSDATorch.from_prefix(K,V,Q,**options)
        pure = SafeSDATorch.from_prefix(K,V,Q,**options,delta_enabled=False,archive_capacity=safe.capacity)
        expanded = SafeSDATorch.from_prefix(K,V,Q,**options,delta_enabled=False)
        self.assertTrue(torch.equal(safe.archive()[0],pure.archive()[0]))
        self.assertGreater(expanded.capacity,safe.capacity)
        for i in range(20):
            a,info = safe.step(Q[:,i],K[:,i],V[:,i],details=True)
            b = pure.step(Q[:,i],K[:,i],V[:,i])
            self.assertEqual(a.dtype,torch.bfloat16)
            self.assertTrue(torch.equal(b,info["base"].bfloat16()))
            self.assertTrue(torch.isfinite(a).all())
            self.assertLessEqual(safe.payload_bytes_per_head,options["budget_bytes"])
            self.assertTrue((info["correction"].norm(dim=-1) <= .100001 * info["base"].norm(dim=-1)+1e-7).all())

    def test_autocast_does_not_change_read(self):
        K,V,Q = map(torch.from_numpy,(self.k,self.v,self.q))
        c = SafeSDATorch.from_prefix(K,V,Q,**self.args)
        a = c.read(Q[:,0])
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            b = c.read(Q[:,0])
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_global_default_dtype_does_not_change_read(self):
        K,V,Q = map(torch.from_numpy,(self.k,self.v,self.q))
        c = SafeSDATorch.from_prefix(K,V,Q,**self.args)
        a = c.read(Q[:,0])
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            b = c.read(Q[:,0])
        finally:
            torch.set_default_dtype(previous)
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_empty_and_validation(self):
        K,V,Q = map(torch.from_numpy,(self.k,self.v,self.q))
        t = SafeSDATorch.from_prefix(K[:,:0],V[:,:0],Q[:,:0],budget_bytes=48+28)
        self.assertEqual(t.read(Q[:,0]).abs().max().item(),0)
        t.step(Q[:,0],K[:,0],V[:,0])
        old = t.archive()[0]
        with self.assertRaises(ValueError):
            t.step(Q[:,0],K[:,0]*float("nan"),V[:,0])
        self.assertTrue(torch.equal(old,t.archive()[0]))
        t.step(Q[:,1],K[:,1],V[:,1])
        self.assertTrue(torch.equal(t.archive()[0],K[:,1:2]))
        self.assertGreater(t.delta_state().abs().max().item(),0)

    def test_causal_mass_parity(self):
        from summer_delta_attention import causal_attention_mass
        result = causal_attention_mass_torch(torch.from_numpy(self.k),torch.from_numpy(self.q),observation_window=7)
        np.testing.assert_allclose(result.numpy(),causal_attention_mass(self.k,self.q,observation_window=7),atol=1e-6)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA not available")
    def test_cuda_smoke(self):
        K,V,Q = (torch.from_numpy(x).cuda().half() for x in (self.k,self.v,self.q))
        t = SafeSDATorch.from_prefix(K,V,Q,**self.args)
        result = t.step(Q[:,0],K[:,0],V[:,0])
        self.assertTrue(result.is_cuda)
        self.assertTrue(torch.isfinite(result).all())
        self.assertLessEqual(t.payload_bytes_per_head,t.budget_bytes)
