"""Development-only selection. No held-out imports or labels."""
import os
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
from pathlib import Path
from itertools import product
from time import monotonic
from multiprocessing import get_context
import argparse,json
import numpy as np
import pandas as pd
from research.precision import run
from research.precision.memory import Layout,expand,unit,features,gate,ridge
from .data import dev,alphas,caps,bits,sample,n
from .model import ROOT,NBINS,bins,layout,attention
from .stream import pack,_native

OUT=ROOT/'results'
METHODS=('B','W','D','N','WD','WN','DN','WDN')
PROFILES=('uniform','mix','teacher')
PEN=(0.,-1.,-2.,-16.,16.,128.)
GATES=list(run.GATES)
# Inputs for the six second moments of [attention, fallback, target].
def gram(a,f,t,group):
    dot=lambda u,v:np.einsum('ij,ij->i',u,v,dtype=np.float64)/t.shape[1]
    return np.stack([np.bincount(group,weights=v,minlength=2*NBINS)
        for v in [dot(a,a),dot(f,f),dot(t,t),dot(a,f),dot(a,t),dot(f,t),np.ones(len(t))]],axis=-1)

def fit_null(g):
    """2D simplex constrained least squares per bin with 24 pooled pseudo-observations."""
    total=g.sum(axis=0)
    reg=g+24*total[None,:]/total[-1]
    aa,ff,tt,af,at,ft,count=reg.T
    def clip(x):return np.minimum(1.,np.maximum(0.,x))
    det=aa*ff-af*af
    denom=np.maximum(det,1.e-20)
    uncon_a=(at*ff-ft*af)/denom
    uncon_f=(ft*aa-at*af)/denom
    valid=(det>1e-20)&(uncon_a>=0)&(uncon_f>=0)&(uncon_a+uncon_f<=1.)
    zero=np.zeros_like(aa)
    edge=clip((at-ft-af+ff)/np.maximum(aa+ff-2*af,1.e-20))
    a=np.stack((np.where(valid,uncon_a,0.),clip(at/np.maximum(aa,1.e-20)),zero,edge))
    f=np.stack((np.where(valid,uncon_f,0.),zero,clip(ft/np.maximum(ff,1.e-20)),1-edge))
    def cost(m,a,f):
        aa,ff,tt,af,at,ft,_=m.T
        return aa*a*a + ff*f*f +tt +2*(af*a*f-at*a-ft*f)
    j=cost(reg,a,f).argmin(axis=0)
    ii=np.arange(len(j))
    a=a[j,ii].astype('f').astype(float)
    f=f[j,ii].astype('f').astype(float)
    return float(cost(g,a,f).sum()/total[-1]),np.stack((a,f),axis=1).tolist()

def temp_choices(teacher):
    return (float(np.sqrt(32.)),8.,16.) if teacher else (24.,40.,64.)
def fit_shape(c,b,d,mode,w,streams):
    s=layout(n,c*1024,b,d,mode)
    base=dict(n=n,cap=c,bits=b,d=d,state=mode,window=w,bytes=s.size,retained=s.b,state_bytes=s.state_bytes)
    betas=list(run.rates(s))
    penalties=PEN if s.b<n else (0.,)
    params=list(product(betas,penalties))
    m=len(params)
    fit=np.zeros((3,m,len(GATES)))
    soft=np.zeros(3)
    null=np.zeros((3,m,3,2*NBINS,7))
    for k,v,j,Q,Y,T in streams:
        M=[]
        for i,beta in enumerate(betas):
            buf=pack(k,v,j,s.cap,b,d,beta,mode,w)
            xx,yy,st=expand(s,buf)
            if i==0:
                x,y=xx,yy
                q=unit(Q[:768,:d])
                idx,top,gap,scores=features(q,x)
                near=y[idx].astype(float)
                group=bins(idx,top,gap,s.b,w)
                gates=np.array([gate(top,gap,p) for p in GATES],dtype=float)
                square=gates*gates
            else:
                assert np.array_equal(xx,x) and np.array_equal(yy,y)
            for lam in penalties:
                M.append(q@ridge(x,y,st,lam))
        fall=np.array(M,dtype=float)
        for pi,profile in enumerate(PROFILES):
            teacher=profile=='teacher'
            length=768 if profile=='mix' else 384
            target=T if teacher else Y[:length]
            gg,gg2=gates[:,:length],square[:,:length]
            f=fall[:,:length]
            dif=f-target
            dl=near[:length]-f
            l=2*(dif*dl).mean(axis=-1)
            qq=(dl*dl).mean(axis=-1)
            fit[pi]+=(dif**2).mean(axis=(1,2))[:,None]+(l@gg.T+qq@gg2.T)/length
            tau=float(np.sqrt(32)) if teacher else 32.
            soft[pi]+=np.mean((attention(scores[:length],y,tau)-target)**2)
            for ti,temp in enumerate(temp_choices(teacher)):
                a=attention(scores[:length],y,temp)
                for fi,z in enumerate(f):
                    null[pi,fi,ti]+=gram(a,z,target,group[:length])
    fit/=len(streams)
    soft/=len(streams)
    out=[]
    for pi,profile in enumerate(PROFILES):
        teacher=profile=='teacher'
        fi,gi=np.unravel_index(fit[pi].argmin(),fit[pi].shape)
        beta,lam=params[fi]
        options=[dict(base,profile=profile,mode='nearest',gate=GATES[gi],penalty=lam,beta=beta,dev_mse=float(fit[pi,fi,gi])),
                 dict(base,profile=profile,mode='soft',temperature=float(np.sqrt(32)) if teacher else 32.,beta=betas[0],dev_mse=float(soft[pi]))]
        out.append(min(options,key=lambda p:p['dev_mse']))
        candidates=[]
        for fi,(beta,lam) in enumerate(params):
            for ti,temp in enumerate(temp_choices(teacher)):
                mse,weights=fit_null(null[pi,fi,ti])
                candidates.append(dict(base,profile=profile,mode='null',temperature=temp,beta=beta,penalty=lam,weights=weights,dev_mse=mse))
        out.append(min(candidates,key=lambda p:p['dev_mse']))
    return out

def train_one(job):
    c,b=job
    start=monotonic()
    streams=[sample(seed,a) for seed,a in product(dev,alphas)]
    candidates=[]
    for d in (32,16):
        kv=Layout(n,c*1024,b,d,'K')
        for mode in ([True,'auto',False] if kv.b<n else [True,'auto']):
            p=Layout(n,c*1024,b,d,'P' if mode else 'K')
            for w in (0,min(64,p.b-2)):
                candidates.extend(fit_shape(c,b,d,mode,w,streams))
    chosen=[]
    for m,profile in product(METHODS,PROFILES):
        matches=[p for p in candidates if (p['profile']==profile and ('W' in m)==bool(p['window'])
            and ('N' in m)==(p['mode']=='null') and ('D' in m)==(p['state'] is not True))]
        best=min(matches,key=lambda p:(p['dev_mse'],p['bytes'],-p['d']))
        chosen.append(dict(best,method=m))
    info=[{k:v for k,v in p.items() if k not in ('gate','weights')} for p in candidates]
    print('locked',c,b,round(monotonic()-start,2),flush=True)
    return chosen,info
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=6)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    _native()
    start=monotonic()
    with get_context('fork').Pool(args.jobs) as pool:
        runs=pool.map(train_one,list(product(caps,bits)),chunksize=1)
    policies=[p for pp,_ in runs for p in pp]
    (OUT/'policies.json').write_text(json.dumps(policies,indent=1,allow_nan=False,sort_keys=True)+'\n')
    pd.DataFrame([p for _,cc in runs for p in cc]).to_csv(OUT/'selection.csv',index=False)
    print('seconds',monotonic()-start,flush=True)
