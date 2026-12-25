"""Independent audit counterexamples: finite extreme writes, FP16 and budgets."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
from summer_delta_attention import SummerDeltaAttention as SDA, SummerDeltaAttentionPlus as Plus


def modes():
    return ((SDA,{}),(Plus,{'bits':4,'gated':False,'exact_identity':True}),
            (Plus,{'bits':4,'gated':False,'exact_identity':False}))


class AdversarialNumerics(unittest.TestCase):
    def test_opposite_extreme_writes_remain_finite(self):
        for cls,kw in modes():
            for dtype in (np.float32,np.float64):
                with self.subTest(cls=cls,dtype=dtype,exact=kw.get('exact_identity')):
                    m=cls(2,1,capacity=1,beta=1,dtype=dtype,**kw)
                    peak=np.finfo(dtype).max
                    with np.errstate(over='raise',invalid='raise'):
                        m.write([1,0],[peak])
                        m.write([1,0],[-peak])
                        got=m.read([1,0])[0]
                    self.assertTrue(np.isfinite(m.state).all())
                    self.assertEqual(m.archive_size,1)
                    self.assertAlmostEqual(float(got/-peak),1.,places=6)

    def test_unrepresentable_state_update_is_atomic(self):
        for cls,kw in modes():
            for dtype in (np.float32,np.float64):
                with self.subTest(cls=cls,dtype=dtype,exact=kw.get('exact_identity')):
                    m=cls(2,1,capacity=2,beta=1,dtype=dtype,**kw)
                    peak=np.finfo(dtype).max
                    m.write([1,0],[peak]);m.write([0,1],[peak])
                    arrays={name:x.copy() for name,x in vars(m).items() if isinstance(x,np.ndarray)}
                    rng=copy.deepcopy(m._rng.bit_generator.state)
                    seen,size=m._seen,m._size
                    with np.errstate(over='raise',invalid='raise'):
                        with self.assertRaisesRegex(ValueError,'finite state range'):
                            m.write([1,-1],[peak])
                    for name,x in arrays.items():
                        np.testing.assert_array_equal(x,getattr(m,name))
                    self.assertEqual((seen,size),(m._seen,m._size))
                    self.assertEqual(rng,m._rng.bit_generator.state)

    def test_gate_one_bypasses_unrepresentable_fast_projection(self):
        for dtype in (np.float32,np.float64):
            for exact in (True,False):
                peak=np.finfo(dtype).max
                m=Plus(2,1,bits=4,capacity=2,dtype=dtype,beta=1,
                       exact_identity=exact,gated=False)
                m.write([1,0],[peak]);m.write([0,1],[peak])
                with np.errstate(over='raise',invalid='raise'):
                    got=m.read([1,1])[0]
                self.assertTrue(np.isfinite(got))
                self.assertAlmostEqual(float(got/peak),1.,places=6)

    def test_out_of_range_read_is_explicit_scalar_and_batch(self):
        peak=np.finfo(np.float32).max
        m=SDA(2,1,capacity=0,dtype=np.float32,beta=1)
        m.write([1,0],[peak]);m.write([0,1],[peak])
        for run in (lambda:m.read([1,1]),lambda:m.read_batch([[1,1]])):
            with np.errstate(over='raise',invalid='raise'):
                with self.assertRaisesRegex(ValueError,'finite output range'):
                    run()

    def test_bad_configurations_rejected_before_work(self):
        for kwargs in ({"threshold":np.nan},{"threshold":2},{"gate_temperature":np.inf},
                       {"gate_temperature":np.nan},{"softmax_scale":np.inf},
                       {"softmax_scale":np.nan},{"top_m":1.5},{"probe":True},
                       {"n_clusters":2.5},{"capacity":1.5},{"bits":True}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                Plus(2,1,**kwargs)
        for kwargs in ({"probe":0},{"n_clusters":1.5},{"bits":1},{"dtype":np.int32}):
            with self.assertRaises(ValueError):
                Plus.capacity_for_budget(1000,2,1,**kwargs)
        m=Plus(np.int64(2),np.int64(1),bits=np.int64(4),top_m=np.int64(1))
        m.write([1,0],[2]);self.assertTrue(np.isfinite(m.read([1,0])).all())

    def test_large_finite_softmax_scale(self):
        m=Plus(2,1,bits=4,dtype=np.float32,capacity=2,gated=False,softmax_scale=1e200)
        m.write([1,0],[1]);m.write([0,1],[9])
        with np.errstate(over="raise",invalid="raise"):
            np.testing.assert_allclose(m.read([1,0]),[1],rtol=1e-6)

    def test_impossible_budget_is_error(self):
        for exact in (True,False):
            for budget in (1,0,-1,np.inf,np.nan):
                with self.assertRaises(ValueError):
                    Plus.capacity_for_budget(budget,64,64,bits=4,dtype=np.float32,
                                             exact_identity=exact)
            self.assertEqual(Plus.capacity_for_budget(16384,64,64,bits=4,dtype=np.float32,
                                                      exact_identity=exact),0)

    @unittest.skipUnless(np.finfo(np.longdouble).max > np.finfo(np.float64).max,
                         'platform longdouble has no extended range')
    def test_compact_extended_precision_keys_do_not_collapse(self):
        for mag in ('1e400','1e-400'):
            base=np.longdouble(mag)
            a=np.array([base,base/100],dtype=np.longdouble)
            b=np.array([base,base/50],dtype=np.longdouble)
            for exact in (True,False):
                m=Plus(2,1,dtype=np.longdouble,bits=4,capacity=3,exact_identity=exact,gated=False)
                with np.errstate(over='raise',invalid='raise'):
                    m.write(a,[1]);m.write(b,[9])
                self.assertEqual(m.archive_size,2)
                self.assertTrue(np.isfinite(m.state).all())

    def test_fp16_empty_cluster_does_not_poison_index(self):
        keys=np.array([[1.,x] for x in np.linspace(.001,.08,32)]+
                      [[-1.,x] for x in np.linspace(.001,.08,32)])
        for exact in (True,False):
            m=Plus(2,1,capacity=64,bits=2,dtype=np.float16,exact_identity=exact,
                   use_state=False,n_clusters=2,probe=1,seed=0,top_m=1,gated=False)
            for k in keys:m.write(k,[1 if k[0]>0 else -1])
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                m.read([1,0])
            self.assertTrue(np.isfinite(m._cent).all())
            self.assertFalse(m._dirty)
            self.assertEqual(sum(len(a) for a in m._members),m.archive_size)

    def test_index_failure_preserves_dirty_flag(self):
        m=Plus(3,1,capacity=70,n_clusters=8,probe=1)
        for k in np.random.default_rng(31).normal(size=(70,3)):m.write(k,[1])
        with patch.object(m,'_decode_keys',side_effect=ValueError('injected decode failure')):
            with self.assertRaisesRegex(ValueError,'injected'):
                m.read([1,0,0])
        self.assertTrue(m._dirty)
        self.assertTrue(np.isfinite(m.read([1,0,0])).all())
        self.assertFalse(m._dirty)

    def test_fp16_high_dimension_normalizes_before_cast(self):
        key=np.ones(65536,dtype=np.float16)
        for cls,kw in modes():
            m=cls(len(key),1,capacity=1,dtype=np.float16,**kw)
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                m.write(key,[1])
                np.testing.assert_allclose(m.read(key),[1],atol=.02)
                if cls is SDA:
                    np.testing.assert_allclose(m.read_batch([key]),[[1]],atol=.02)


if __name__=='__main__':unittest.main()
