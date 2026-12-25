"""Regression coverage for the ten December 25 audit items."""
import unittest
import numpy as np
from summer_delta_attention import SummerDeltaAttention as SDA, SummerDeltaAttentionPlus as Plus

try:
    import torch
except ImportError:
    torch = None


class AuditFixes(unittest.TestCase):
    def test_float32_scaled_keys_reference(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            k, s = rng.normal(size=64), rng.uniform(.01, 100)
            m = SDA(64, 1, capacity=8, dtype=np.float32, beta=.5, threshold=.9)
            m.write(k, [1]); m.write(s*k, [9])
            self.assertEqual(m.archive_size, 1)
            np.testing.assert_allclose(m.read(k), [9], atol=1e-4)

    def test_plus_overwrite_scaled_and_signed_zero(self):
        rng = np.random.default_rng(77)
        for dtype in (np.float32, np.float64):
            for bits in (None, 4, 8):
                m = Plus(2, 1, capacity=4, bits=bits, dtype=dtype, gated=False)
                m.write([1, 0.], [1]); m.write([1, -0.], [9])
                self.assertEqual(m.archive_size, 1)
                np.testing.assert_allclose(m.read([1, 0]), [9], rtol=1e-6)
                for _ in range(200):
                    k = rng.normal(size=64)
                    s = rng.uniform(.01, 100)
                    m = Plus(64, 1, capacity=4, bits=bits, dtype=dtype, gated=False)
                    m.write(k, [1]); m.write(s*k, [9])
                    self.assertEqual(m.archive_size, 1)
                    np.testing.assert_allclose(m.read(k), [9], rtol=1e-6)

    def test_no_false_merge_close_distinct_keys_and_quantization_collisions(self):
        for cls, kw in ((SDA, {}), (Plus, {'bits': None}), (Plus, {'bits': 4})):
            m = cls(2, 1, capacity=8, dtype=np.float32, **kw)
            # Nearly identical compared to a naive FP32 cosine threshold,
            # but distinct well above the declared 1e-9 cosine deficit.
            for k in ([1, 0], [1, .001], [-1, 0]):
                m.write(k, [1])
            self.assertEqual(m.archive_size, 3)
        for cls, kw in ((SDA, {}), (Plus, {'bits': 4})):
            m = cls(64, 1, capacity=512, dtype=np.float32, **kw)
            for k in np.random.default_rng(1).normal(size=(512, 64)):
                m.write(k, [0])
            self.assertEqual(m.archive_size, 512)

    def test_plus_scale_dynamic_range(self):
        for dtype in (np.float32, np.float64):
            for bits in (2, 4, 8):
                for val in (0., 1e-25, 1e-6, 5e5, 1e7, 1e30, -1e30):
                    m = Plus(2, 1, capacity=1, bits=bits, dtype=dtype, gated=False)
                    m.write([1, 0], [val])
                    got = m.read([1, 0])
                    self.assertTrue(np.isfinite(got).all())
                    np.testing.assert_allclose(got, [val], rtol=2e-6, atol=0)

    def test_plus_extreme_finite_scale(self):
        for dtype in (np.float32, np.float64):
            for bits in (2, 4, 8):
                top = np.finfo(dtype).max
                tiny = np.nextafter(dtype(0), dtype(1))
                for v in (top, tiny):
                    m = Plus(2, 1, capacity=1, bits=bits, dtype=dtype, gated=False)
                    with np.errstate(over="raise", invalid="raise"):
                        m.write([1,0],[v])
                        result=m.read([1,0])[0]
                    self.assertTrue(np.isfinite(result))
                    self.assertAlmostEqual(float(result / v), 1, places=6)

    def test_plus_invalid_value_is_atomic(self):
        m = Plus(2, 1, capacity=2, bits=4)
        m.write([0, 1], [2])
        before = m.state.copy(), m._kq.copy(), m._vq.copy(), m._seen
        with self.assertRaises(ValueError):
            m.write([1, 0], [np.inf])
        for a,b in zip(before[:3], (m.state,m._kq,m._vq)):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(before[3], m._seen)

    def test_plus_cluster_count_clamped(self):
        m = Plus(16, 4, capacity=200, n_clusters=100, probe=4)
        for k in np.random.default_rng(1).normal(size=(70,16)):
            m.write(k, np.ones(4))
        self.assertEqual(m.read(np.ones(16)).shape, (4,))
        self.assertEqual(len(m._cent), 70)

    def test_read_schedule_does_not_change_reservoir_or_final_index(self):
        def run(reads):
            m = Plus(16, 1, capacity=80, seed=5)
            for j,k in enumerate(np.random.default_rng(2).normal(size=(400,16))):
                m.write(k,[j])
                if reads and j % 50 == 49:
                    m.read(k)
            m.read(np.ones(16))
            return m
        a,b = run(False),run(True)
        for name in ('_kq','_ks','_vq','_vs','_identity','state','_cent'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        for x,y in zip(a._members,b._members):
            np.testing.assert_array_equal(x,y)

    def test_cosine_is_bounded_and_matches_decoded_direction(self):
        rng = np.random.default_rng(3)
        keys = rng.normal(size=(256,64))
        m = Plus(64, 1, capacity=256, bits=4, top_m=1, gate_temperature=0,
                 threshold=.99, n_clusters=1, probe=1, dtype=np.float32)
        for k in keys:
            m.write(k,[1])
        dk=m._decode(m._kq[:256],m._ks[:256])
        np.testing.assert_allclose(np.linalg.norm(dk, axis=1),1,atol=2e-6)
        for i,k in enumerate(keys):
            _,info=m.read(k,details=True)
            expected=np.clip((dk / np.linalg.norm(dk,axis=1,keepdims=True)) @ (k/np.linalg.norm(k)),-1,1).max()
            self.assertLessEqual(info['similarity'],1.)
            self.assertAlmostEqual(info['similarity'],expected,places=6)
            self.assertEqual(info['gate'],float(info['similarity']>=.99))

    def test_index_and_allocated_memory_accounting(self):
        for dtype in (np.float32,np.float64):
            for bits in (None, 4, 8):
                m=Plus(16,3,capacity=100,dtype=dtype,bits=bits,probe=2,n_clusters=7)
                for k in np.random.default_rng(6).normal(size=(80,16)):
                    m.write(k,[1,2,3])
                m.read(np.ones(16))
                self.assertEqual(m.bytes_of_index,m._cent.nbytes+sum(a.nbytes for a in m._members))
                self.assertGreaterEqual(m.allocated_array_bytes,m.bytes_of_state_and_archive+m.bytes_of_index)
                budget=60*1024
                cap=Plus.capacity_for_budget(budget,16,3,dtype=dtype,bits=bits,probe=2,n_clusters=7)
                def total(n):
                    c=min(7,n)
                    idx=(c*16*np.dtype(dtype).itemsize+n*4) if n>=64 and c>2 else 0
                    return 16*3*np.dtype(dtype).itemsize+n*Plus.entry_bytes(16,3,bits,dtype)+idx
                self.assertLessEqual(total(cap),budget)
                self.assertGreater(total(cap+1),budget)

    def test_duplicate_reservoir_write_counter_documented(self):
        for cls in (SDA,Plus):
            m=cls(2,1,capacity=1,seed=0)
            for _ in range(19):
                m.write([1,0],[1])
            self.assertEqual(m._seen,19)
            self.assertEqual(m.archive_size,1)


@unittest.skipIf(torch is None, "install optional trainable extra")
class SoftChunkAudit(unittest.TestCase):
    def test_numpy_integer_chunk(self):
        from summer_delta_attention.softchunk import delta_state_chunked
        k=torch.randn(1,4,2)
        v=torch.randn(1,4,1)
        torch.testing.assert_close(delta_state_chunked(k,v,chunk_size=np.int64(2)),
                                   delta_state_chunked(k,v,chunk_size=2))
        with self.assertRaises(ValueError):
            delta_state_chunked(k,v,chunk_size=np.bool_(True))

    def test_empty_archive_validates_gate_mask_and_batch(self):
        from summer_delta_attention.softchunk import soft_archive_read
        q=torch.ones(2,3,2); k=torch.ones(2,4,2); v=torch.ones(2,4,1)
        state=torch.ones(2,2,1); empty=torch.empty(0,dtype=torch.long)
        gate=torch.ones(2,3,1)
        torch.testing.assert_close(soft_archive_read(q,k,v,empty,state,gate=gate),torch.bmm(q,state))
        cases=[(empty,torch.ones(1),None),
               (torch.empty(3,0,dtype=torch.long),gate,None),
               (empty,gate,torch.ones(2,1,dtype=torch.bool)),
               (empty,gate,torch.ones(2,0))]
        for indices,bad_gate,mask in cases:
            with self.assertRaises(ValueError):
                soft_archive_read(q,k,v,indices,state,gate=bad_gate,archive_mask=mask)

    def test_softchunk_position_semantics_retained(self):
        from summer_delta_attention.softchunk import soft_archive_read,reservoir_indices
        q=k=torch.ones(1,2,1); v=torch.tensor([[[1.],[9.]]])
        state=torch.zeros(1,1,1)
        out=soft_archive_read(q,k,v,reservoir_indices(2,2),state,gate=torch.ones(1,2,1))
        torch.testing.assert_close(out,torch.full((1,2,1),5.))

if __name__=='__main__':
    unittest.main()
