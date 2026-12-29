"""Evaluate locked policies on complete paired streams. All caches are transient."""
import os
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
from collections import defaultdict
from functools import lru_cache
from itertools import product
from time import monotonic
import argparse,json,hashlib
from multiprocessing import get_context
import pandas as pd
import numpy as np
from research.precision.memory import expand,unit,features,gate,ridge
from .data import seeds,alphas,caps,bits,sample,dev
from .model import ROOT,layout,store,read,attention,bins
from .stream import _native

OUT=ROOT/'results'
COLS='seed alpha cap bits method task bytes mse profile'.split()
@lru_cache(maxsize=1)
def policies():
    rows=json.loads((OUT/'policies.json').read_text())
    by_layout=defaultdict(list)
    assert len(rows)==len(caps)*len(bits)*8*3
    for p in rows:
        key=p['cap'],p['bits'],p['d'],p['window'],p['retained'],p['state_bytes']
        by_layout[key].append(p)
    return by_layout

def fast_features(q,x):
    """Top two via two reductions; preserve the reference tie resolution."""
    scores=q@x.T
    rows=np.arange(len(scores))
    idx=scores.argmax(1)
    top=scores[rows,idx]
    scores[rows,idx]=-np.inf
    gap=top-scores.max(1)
    scores[rows,idx]=top
    for i in np.flatnonzero(gap<1.e-5):
        near=np.flatnonzero(scores[i]>=top[i]-1.e-5)
        delta=x[near].astype(float)-q[i]
        idx[i]=near[np.sum(delta**2,axis=1).argmin()]
    return idx,top,gap,scores

def evaluate_batch(seed,alpha,verify=False,only=None):
    k,v,j,Q,Y,T=sample(seed,alpha)
    output=[]
    for (cap,b,d,w,count,st),group in policies().items():
        if only and (cap,b) not in only: continue
        limit=384 if all(p['profile']=='teacher' for p in group) else (768 if seed in dev else 1152)
        q=unit(Q[:limit,:d])
        cache,attention_cache={},{}
        for p in group:
            teacher=p['profile']=='teacher'
            length=384 if teacher else limit
            s=layout(len(k),cap*1024,b,d,p['state'])
            assert s.b==count and s.state_bytes==st and s.size==p['bytes']<=cap*1024
            key=p['state'],p['beta']
            if key not in cache:
                buf=store(p,k,v,j)
                assert buf.nbytes==s.size
                x0,y0,state=expand(s,buf)
                if not cache:
                    x,y=x0,y0
                    idx,top,gap,scores=fast_features(q,x)
                    if verify:
                        for aa,bb in zip((idx,top,gap,scores),features(q,x)):
                            np.testing.assert_array_equal(aa,bb)
                    which=bins(idx,top,gap,len(x),w)
                else:
                    assert np.array_equal(x,x0) and np.array_equal(y,y0)
                cache[key]=buf,state
            buf,state=cache[key]
            mode=p['mode']
            if mode!='soft':
                pred=q[:length]@ridge(x,y,state,p['penalty'])
            if mode!='nearest':
                tau=p['temperature']
                if tau not in attention_cache:
                    attention_cache[tau]=attention(scores,y,tau)
                avg=attention_cache[tau][:length]
            if mode=='null':
                a,r=np.asarray(p['weights'],np.float32)[which[:length]].T
                z=a[:,None]*avg+r[:,None]*pred
            elif mode=='nearest':
                g=gate(top[:length],gap[:length],p['gate'])[:,None]
                z=g*y[idx[:length]]+(1-g)*pred
            else:
                assert mode=='soft'
                z=avg
            if verify:
                np.testing.assert_allclose(z,read(p,buf,Q[:length]),atol=5.e-6,rtol=1.e-5)
            err=((z-(T if teacher else Y[:length]))**2).reshape(-1,384*16).mean(1)
            assert np.isfinite(err).all()
            tasks=('teacher',) if teacher else ('uniform','recent','early')
            for task,mse in zip(tasks,err):
                output.append((seed,alpha,cap,b,p['method'],task,s.size,mse,p['profile']))
    return output

def seed_data(seed):
    return [r for a in alphas for r in evaluate_batch(seed,a,verify=seed==seeds[0] and a==0.)]

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=6)
    args=ap.parse_args()
    _native();policies()
    digest=lambda:hashlib.sha256((OUT/'policies.json').read_bytes()).hexdigest()
    stamp=digest()
    print('Frozen',stamp,'groups',len(policies()),flush=True)
    start=monotonic()
    with get_context('fork').Pool(args.jobs) as pool:
        for i,block in enumerate((seeds[:64],seeds[64:])):
            records=[]
            for step,rows in enumerate(pool.imap_unordered(seed_data,block,chunksize=1)):
                records.extend(rows)
                if (step+1)%8==0:print('AB'[i],step+1,round(monotonic()-start,1),flush=True)
            df=pd.DataFrame(records,columns=COLS).sort_values(COLS[:6]+['profile'])
            assert len(df)==64*2*24*8*7 and digest()==stamp
            df.to_csv(OUT/('run'+'AB'[i]+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    with (OUT/'test.csv.gz').open('wb') as f:
        import gzip,shutil
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:
            for name in ('runA','runB'):
                with gzip.open(OUT/(name+'.csv.gz'),'rb') as stream:
                    if name=='runB':stream.readline()
                    shutil.copyfileobj(stream,z)
    for name in ('runA','runB'):(OUT/(name+'.csv.gz')).unlink()
    print('Completed, seconds',monotonic()-start,flush=True)
