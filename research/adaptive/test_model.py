"""Re-run numerical checks independently of the statistics routine."""
import unittest
from itertools import product
import json
import numpy as np
from scipy.special import softmax
from research.precision import run
from research.precision.memory import expand,unit,ridge
from .model import (AdaptiveSDA, ROOT, layout, bins, load_policy, read, store,
                    calibration_weights, decode, stable_features)
from .data import sample,caps,bits,seeds,dev
from .train import fit_null,gram

class TestModel(unittest.TestCase):
    def test_simplex(self):
        # Verify optimality by the first-order inequality against all vertices.
        rng=np.random.default_rng(312)
        for typ in ('independent','same','zero','correlated'):
            a,f,y=rng.normal(size=(3,112,16))
            if typ=='same': f=a
            if typ=='zero': f*=0
            if typ=='correlated': y=.23*a+.56*f+.04*y
            groups=np.arange(len(y))%28
            m=gram(a,f,y,groups)
            mse,w=fit_null(m)
            w=np.asarray(w)
            z=w[groups,0,None]*a+w[groups,1,None]*f
            self.assertAlmostEqual(mse,np.mean((z-y)**2),12)
            self.assertTrue((w>=0).all() and (w.sum(1)<=1.).all())
            for i,(u,v) in enumerate(w):
                weights=(groups==i)+np.full(len(y),24/len(y))
                err=u*a+v*f-y
                g0=np.sum(weights[:,None]*err*a)/16
                g1=np.sum(weights[:,None]*err*f)/16
                self.assertGreaterEqual(min(0,g0,g1)-u*g0-v*g1,-1.e-5)
    def test_no_overlap(self):
        self.assertTrue(len(set(seeds))==128 and not set(dev)&set(seeds))
        k,v,j,q,y,t=sample(seeds[0],.8)
        _,_,_,u,target=run.data(seeds[0],512,.8,run.NOISE[:3])
        np.testing.assert_array_equal(q[:384],u)
        np.testing.assert_array_equal(y[:384],target)
        np.testing.assert_allclose(t,softmax(np.sqrt(32.)*(q[:384]@k.T),axis=-1)@v,atol=1e-14,rtol=0)
    def test_archived_policies(self):
        ps=json.loads((ROOT/'results/policies.json').read_text())
        self.assertEqual(len(ps),576)
        for p in ps:
            s=layout(p['n'],1024*p['cap'],p['bits'],p['d'],p['state'])
            self.assertEqual(s.size,p['bytes'])
            self.assertEqual(s.b,p['retained'])
            self.assertEqual(s.state_bytes,p['state_bytes'])
            self.assertEqual('W' in p['method'],p['window']>0)
            self.assertEqual('D' in p['method'],p['state'] is not True)
            self.assertEqual('N' in p['method'],p['mode']=='null')
            if p['mode']=='null':
                w=np.array(p['weights'])
                self.assertEqual(w.shape,(28,2))
                self.assertTrue((w>=0).all() and (w.sum(1)<=1.0000001).all())
                fixed = calibration_weights(p)
                self.assertTrue(np.all(np.min(fixed,axis=1) <= 1-np.max(fixed,axis=1)))
                np.testing.assert_allclose(fixed,w,atol=6e-8,rtol=0)
                np.testing.assert_array_equal(w,p['weights'])
            self.assertTrue(np.isfinite(p['dev_mse']))
    def test_inference(self):
        seed=seeds[0]
        k,v,j,q,y,t=sample(seed,.8)
        for c,b in product(caps,bits):
            p=load_policy(c,b)
            bank=AdaptiveSDA(p,seed=[seed,203,512])
            bank.append(k[0],v[0])
            with self.assertRaises(ValueError):
                bank.snapshot()
            bank.extend(k[1:17],v[1:17]);bank.extend(k[17:301],v[17:301]);bank.extend(k[301:],v[301:])
            with self.assertRaises(ValueError):
                bank.append(k[-1],v[-1])
            z=bank.snapshot()
            self.assertLessEqual(bank.bank.allocated_bytes,c*1024)
            self.assertEqual(z.nbytes,p['bytes'])
            np.testing.assert_array_equal(z,store(p,k,v,j))
            x,val,r=expand(bank.bank.layout,z)
            U=q[::15]
            u=unit(U[:,:p['d']]).astype(float)
            scores=u@x.astype(float).T
            ix=scores.argmax(axis=1)
            top,second=np.sort(scores,axis=1)[:,[-1,-2]].T
            ident=bins(ix,top,top-second,len(x),p['window'])
            a,f=np.asarray(p['weights'])[ident].T
            r=ridge(x,val,r,p['penalty'])
            expected=a[:,None]*(softmax(p['temperature']*scores,axis=1)@val)+f[:,None]*(u@r)
            np.testing.assert_allclose(bank.read(U),expected,atol=8.e-5,rtol=5.e-5)

    def assert_batch_invariance(self, policy, payload, queries):
        """Include full tiles, partial tiles, duplicate rows and permutations."""
        rng = np.random.default_rng(377)
        expected = np.vstack([read(policy, payload, row[None]) for row in queries])
        for n in (1, 32, 63, 64, 65, 101, 384):
            with self.subTest(size=n, mode=policy['mode'], bits=policy['bits']):
                order = rng.permutation(np.arange(n) % len(queries))
                got = read(policy, payload, queries[order])
                np.testing.assert_array_equal(got, expected[order])
        self.assertEqual(read(policy, payload, queries[:0]).shape, (0, 16))

    def test_batch_near_key_tie(self):
        # An exact match and a near match produce a score close to 1.0.
        policy = load_policy(3, 32)
        k = np.random.default_rng(14).normal(size=(512, 32))
        k[-2] = k[-1]
        k[-2, 0] += 5e-4
        v = np.zeros((512, 16))
        v[-2:] = 1
        bank = AdaptiveSDA(policy, seed=17)
        bank.extend(k, v)
        payload = bank.snapshot()
        _, (x, _, _) = decode(policy, payload)
        q = unit(k[-2:, :policy['d']])
        idx, _, _, _ = stable_features(q, x)
        np.testing.assert_array_equal(idx, [len(x)-2, len(x)-1])
        queries = k[-1:-10:-1]
        for p in (policy, dict(policy, mode='soft'),
                  dict(policy, mode='nearest', gate=[0.5, 0.65, 0.02])):
            self.assert_batch_invariance(p, payload, queries)

    def test_batch_at_int4_boundary(self):
        # Keep the layout that initially exposed the 0.65 crossing.
        policy = load_policy(8, 4, path=ROOT / 'results' / 'policies.json')
        k, v, j, queries, _, _ = sample(6_100_000, .8)
        payload = store(policy, k, v, j)
        _, (x, _, _) = decode(policy, payload)
        direction = x[0].astype(float)
        offset = np.random.default_rng(1).standard_normal(32)
        offset -= direction.dot(offset) * direction
        offset /= np.linalg.norm(offset)
        r = .5979252057562234
        query = r * direction + np.sqrt(1-r*r) * offset
        self.assert_batch_invariance(policy, payload, np.vstack([query, queries[::120]]))

    def test_retry_rejected_write(self):
        policy = load_policy(8, 4)
        k, v, _, q, _, _ = sample(6_100_000, .8)
        clean, retry = (AdaptiveSDA(policy, seed=17) for _ in range(2))
        for writer in (clean, retry):
            writer.extend(k[:100], v[:100])
        with self.assertRaises(ValueError):
            retry.append(k[100], np.zeros(17))
        with self.assertRaises(ValueError):
            retry.extend(k[100:143], np.full((43, 16), np.nan))
        self.assertEqual(len(retry.bank), 100)
        self.assertEqual(clean.rng.bit_generator.state, retry.rng.bit_generator.state)
        for writer in (clean, retry):
            writer.extend(k[100:], v[100:])
        np.testing.assert_array_equal(clean.snapshot(), retry.snapshot())
        np.testing.assert_array_equal(clean.read(q), retry.read(q))

    def test_validate_before_projection(self):
        policy = load_policy(12, 4, profile='uniform', path=ROOT / 'results' / 'policies.json')
        self.assertEqual(policy['d'], 16)
        k, v, j, queries, _, _ = sample(seeds[0], .8)
        payload = store(policy, k, v, j)
        q = queries[:2].copy()
        for invalid in (np.nan, np.inf, -np.inf):
            q[0, -1] = invalid
            with self.assertRaises(ValueError):
                read(policy, payload, q)
        masked = np.ma.array(queries[:2], mask=False)
        masked.mask[0, -1] = True
        with self.assertRaises(ValueError):
            read(policy, payload, masked)
        np.testing.assert_array_equal(read(policy, payload, queries[:2].tolist()),
                                      read(policy, payload, queries[:2]))

    def test_rounded_legacy_weights(self):
        for pair in ((1., 1e-9), (1e-30, 1.), (.3, .7), (.1, .9), (.8, .2)):
            w = np.tile(np.array(pair, np.float32), (28, 1))
            old = w.copy()
            fixed = calibration_weights(dict(weights=w))
            np.testing.assert_array_equal(w, old)
            self.assertTrue(np.all(fixed.min(1) <= 1-fixed.max(1)))
            np.testing.assert_array_equal(fixed, calibration_weights(dict(weights=fixed)))

    def test_reject_bad_weights(self):
        policy = load_policy(8, 4)
        for bad in ([np.nan, 0.], [0., -1.], [.6, .5]):
            with self.assertRaises(ValueError):
                calibration_weights(dict(policy, weights=[bad] * 28))
        with self.assertRaises(ValueError):
            calibration_weights(dict(policy, weights=[[0., 0.]] * 27))
if __name__=='__main__':
    unittest.main()
