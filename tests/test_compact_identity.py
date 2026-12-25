"""Test strict/compact archive identities and independent numerical guards."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from summer_delta_attention import SummerDeltaAttentionPlus as Plus


class CompactIdentityTests(unittest.TestCase):
    def test_default_is_exact_and_compact_opt_in(self):
        self.assertTrue(Plus(2, 1).exact_identity)
        for kwargs in ({'bits': None}, {'overwrite_tol': 1e-4}):
            with self.assertRaises(ValueError):
                Plus(2, 1, exact_identity=False, **kwargs)
        with self.assertRaises(ValueError):
            Plus(2, 1, exact_identity='false')

    def test_compact_signed_zero_and_literal_rewrites(self):
        rng = np.random.default_rng(54)
        for dtype in (np.float32, np.float64):
            for bits in (2,4,8):
                m = Plus(64, 1, capacity=8, dtype=dtype, bits=bits,
                         exact_identity=False, gated=False)
                k = np.zeros(64, dtype=dtype); k[0] = 1
                m.write(k, [1])
                k[1] = -0.0
                m.write(k*3, [9])
                self.assertEqual(m.archive_size, 1)
                np.testing.assert_allclose(m.read(k), [9], rtol=1e-6)
                for _ in range(30):
                    k=rng.normal(size=64).astype(dtype)
                    m=Plus(64,1,capacity=2,bits=bits,dtype=dtype,
                           exact_identity=False,gated=False)
                    m.write(k,[1]);m.write(k.copy(),[9])
                    self.assertEqual(m.archive_size,1)
                    np.testing.assert_allclose(m.read(k),[9],rtol=1e-6)

    def test_collision_guard_and_slot_replacement(self):
        m=Plus(2,1,capacity=3,bits=4,exact_identity=False,gated=False,top_m=1)
        # Simulate a forced fingerprint collision, not a real hash break.
        with patch.object(m,'_fingerprint',return_value=np.uint64(17)):
            m.write([1,0],[1]);m.write([0,1],[2]);m.write([-1,0],[3])
            self.assertEqual(m.archive_size,3)
            m.write([0,1],[9])
        self.assertEqual(m.archive_size,3)
        np.testing.assert_allclose(m.read([0,1]),[9],rtol=1e-6)

    def test_rounding_boundary_is_explicitly_approximate(self):
        # The directions differ by 2e-8, far inside exact tolerance, but
        # their second components round to adjacent six-decimal bins.
        k1=[1., .00010049]; k2=[1., .00010051]
        a=Plus(2,1,bits=4,exact_identity=True)
        b=Plus(2,1,bits=4,exact_identity=False)
        for m in (a,b):
            m.write(k1,[1]);m.write(k2,[9])
        self.assertEqual(a.archive_size,1)
        self.assertEqual(b.archive_size,2)

    def test_compact_counts_actual_uint64_identity(self):
        budget=272*1024
        for bits in (4,8):
            for dtype in (np.float32,np.float64):
                cap=Plus.capacity_for_budget(budget,64,64,bits=bits,dtype=dtype,
                                             exact_identity=False)
                strict=Plus.capacity_for_budget(budget,64,64,bits=bits,dtype=dtype)
                self.assertGreater(cap,strict)
                m=Plus(64,64,capacity=cap,bits=bits,dtype=dtype,exact_identity=False)
                self.assertEqual(m._identity.dtype,np.uint64)
                self.assertEqual(m._identity.nbytes,8*cap)
                self.assertEqual(Plus.entry_bytes(64,64,bits,dtype,exact_identity=False),
                                 128*bits/8+2*np.dtype(dtype).itemsize+8)
                def total(n):
                    c=int(n**.5)
                    index=(c*64*np.dtype(dtype).itemsize+n*4) if n>=64 and c>4 else 0
                    return 64*64*np.dtype(dtype).itemsize+n*Plus.entry_bytes(
                        64,64,bits,dtype,exact_identity=False)+index
                self.assertLessEqual(total(cap),budget)
                self.assertGreater(total(cap+1),budget)

    def test_compact_index_and_reservoir_schedule(self):
        def run(read):
            m=Plus(16,1,capacity=80,seed=9,bits=4,exact_identity=False)
            for j,k in enumerate(np.random.default_rng(3).normal(size=(400,16))):
                m.write(k,[j])
                if read and j%40 == 0:m.read(k)
            m.read(np.ones(16))
            return m
        a,b=run(True),run(False)
        for n in ('_identity','_kq','_ks','_vq','_vs','_cent','state'):
            np.testing.assert_array_equal(getattr(a,n),getattr(b,n))


class IndependentGuardTests(unittest.TestCase):
    def test_encode_failure_after_key_encoding_is_atomic(self):
        for exact in (True,False):
            m=Plus(16,2,capacity=80,exact_identity=exact)
            for k in np.random.default_rng(0).normal(size=(80,16)):
                m.write(k,[1.,2.])
            m.read(np.ones(16))
            snapshots={n:getattr(m,n).copy() for n in
                       ('state','_identity','_kq','_vq','_ks','_vs','_cent')}
            rng=copy.deepcopy(m._rng.bit_generator.state)
            seen,size,dirty=m._seen,m._size,m._dirty
            original=m._encode
            def failing(x):
                if x.shape==(2,):
                    raise ValueError("injected value encode error")
                return original(x)
            with patch.object(m,'_encode',side_effect=failing):
                with self.assertRaisesRegex(ValueError,"injected"):
                    m.write(np.ones(16),[3.,4.])
            for n,a in snapshots.items():
                np.testing.assert_array_equal(a,getattr(m,n))
            self.assertEqual((seen,size,dirty),(m._seen,m._size,m._dirty))
            self.assertEqual(rng,m._rng.bit_generator.state)

    def test_read_normalization_rejects_scale_drift(self):
        m=Plus(2,1,capacity=1,bits=4,top_m=1,gated=True,
               gate_temperature=0,threshold=.99,use_state=False)
        m.write([1,0],[9])
        expected=m.read([1,0])
        # Controlled decode-scale perturbation to isolate the read safeguard.
        m._ks[0] *= .5
        np.testing.assert_allclose(m.read([1,0]),expected,rtol=1e-12)

    def test_cosine_clipping_is_independent_last_guard(self):
        m=Plus(2,1,capacity=1,bits=4,top_m=1,gate_temperature=0)
        m.write([1,0],[1])
        # Simulate a decoded direction with a last-bit norm overshoot.
        with patch.object(m,'_decode_keys',return_value=np.array([[1+1e-12,0.]])):
            _,info=m.read([1,0],details=True)
        self.assertEqual(info['similarity'],1.0)


if __name__ == '__main__':
    unittest.main()
