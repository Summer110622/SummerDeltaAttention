from robust import *
from sda_v3 import DiscardMemory
import scipy.integrate as integrate

def check():
    ps=json.loads((OUT/'locked.json').read_text())
    scales=json.loads((OUT/'scales.json').read_text())
    seed=750381
    worst=0.
    total=0
    for n in NS:
        for a in ALPHA:
            k,v,ids,z,systems=signal_states(n,a,seed,ps)
            mem=DiscardMemory(n,seed)
            for key,val in zip(k,v):mem.write(key,val)
            mem.seal()
            assert mem.payload_bytes==n//2*384+4096
            idx,S,par,_=systems[0]
            chosen=pick(k,v,np.arange(n//2))
            c=np.array([scales[f'{n}-{chosen}-P-{s}'] for s in NOISE])
            q=queries_for(k,ids,z,np.random.default_rng(seed).choice(NOISE,Q)[:,None])
            F,B,_=outputs(q,k[idx],v[idx],S,n,par,c)
            H,_=robust(q,k[idx],v[idx],S,n,c)
            for mode,out in zip(['fixed','uniform','adaptive'],[F,B,H]):
                preds=np.array([mem.read(u,mode) for u in q])
                worst=max(worst,float(np.max(abs(preds-out))))
                np.testing.assert_allclose(preds,out,rtol=0,atol=1e-9)
                total+=len(q)
            mem.reset_history()
            assert len(mem.log_evidence)==0
    error=0.
    for noise in NOISE[1:]:
        a=np.sqrt(D)/noise
        for s in np.linspace(-1.,1.,51):
            def integrand(u):
                return np.exp(31*np.log(u)-u*u/2+a*u*s-a*a/2-15*np.log(2)-gammaln(16))
            v=integrate.quad(integrand,0.,40.,epsabs=1e-100,epsrel=1e-10,limit=200)[0]
            error=max(error,abs(np.log(v)-np.interp(s,*table(noise))))
    print('output count', total,'max abs error',worst)
    print('153 grid nodes vs adaptive quadrature [0,40], max log error',error)
    assert error<1e-9
if __name__=='__main__':check()
