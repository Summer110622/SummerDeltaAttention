"""Re-run numerical checks independently of the statistics routine."""
import unittest
from itertools import product
import json
import numpy as np
from scipy.special import softmax
from research.precision import run
from research.precision.memory import expand,unit,ridge
from .model import AdaptiveSDA, ROOT, layout, bins, load_policy, read,store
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
            self.assertTrue((w>=0).all() and (w.sum(1)<=1+1e-7).all())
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
    def test_live_policies(self):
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
            # Ignore a possible confidence-edge crossing from a one-ULP difference.
            qf=unit(U[:,:p['d']]); sf=qf@x.T
            topf,secondf=np.sort(sf,axis=1)[:,[-1,-2]].T
            stable=ident==bins(sf.argmax(1),topf,topf-secondf,len(x),p['window'])
            self.assertGreaterEqual(stable.sum(),len(U)-1)
            np.testing.assert_allclose(bank.read(U)[stable],expected[stable],atol=8.e-5,rtol=5.e-5)
if __name__=='__main__':
    unittest.main()
