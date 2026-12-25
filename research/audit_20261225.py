"""Fixed-input before/after audit (run in each checkout, no external data)."""
import json
import warnings
import numpy as np
from summer_delta_attention import SummerDeltaAttention as SDA, SummerDeltaAttentionPlus as Plus

def measure():
    result={}
    for cls in (SDA,Plus):
        for dtype in (np.float32,np.float64):
            rng=np.random.default_rng(0)
            dup=stale=0
            for _ in range(300):
                k,s=rng.normal(size=64),rng.uniform(.1,10)
                kw={'bits':None,'gated':False} if cls is Plus else {'threshold':.9,'beta':.5}
                m=cls(64,1,capacity=8,dtype=dtype,**kw)
                m.write(k,[1]);m.write(s*k,[9])
                dup+=m.archive_size!=1
                stale+=not np.allclose(m.read(k),[9],atol=1e-4)
            result[f'{cls.__name__}_{np.dtype(dtype)}']={'duplicate':dup,'wrong_latest':stale,'n':300}
    scale={}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for bits, v in ((4,5e5),(8,1e7),(4,1e-6),(8,1e-6)):
            m=Plus(2,1,bits=bits,gated=False)
            m.write([1,0],[v])
            o=float(m.read([1,0])[0])
            scale[f'int{bits}_{v:g}']=o if np.isfinite(o) else 'nonfinite'
    result['scale']=scale
    keys=np.random.default_rng(3).normal(size=(300,64))
    m=Plus(64,1,capacity=300,bits=4,top_m=1,gate_temperature=0,threshold=.99,n_clusters=1,probe=1)
    for k in keys:m.write(k,[1])
    dk=m._decode(m._kq[:300],m._ks[:300])
    norms=np.linalg.norm(dk,axis=1)
    details=[m.read(k,details=True)[1] for k in keys]
    result['int4_cosine']={'n':300,'norm_min':float(norms.min()),'norm_max':float(norms.max()),
                           'scores_above_one':sum(x['similarity']>1 for x in details),
                           'rejected_at_099':sum(x['gate']==0 for x in details)}
    def run(reads):
        m=Plus(16,1,capacity=80,seed=5)
        for j,k in enumerate(np.random.default_rng(2).normal(size=(400,16))):
            m.write(k,[j])
            if reads and j%50==49:m.read(k)
        return m
    a,b=run(False),run(True)
    result['read_schedule_different_slots']=int(np.count_nonzero(np.any(a._kq!=b._kq,axis=1) | np.any(a._vq!=b._vq,axis=1)))
    m=Plus(16,4,capacity=200,n_clusters=100,probe=4)
    for k in np.random.default_rng(1).normal(size=(70,16)):m.write(k,np.ones(4))
    try:m.read(np.ones(16));result['cluster_read']='ok'
    except ValueError:result['cluster_read']='ValueError'
    return result

if __name__=='__main__':
    print(json.dumps(measure(),indent=2,allow_nan=False))
