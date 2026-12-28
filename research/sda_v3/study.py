"""CPU reference. Run from this folder. Uses fresh streams and a common payload cap."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
import sys, json
from scipy.special import expit
from scipy.stats import t
if __package__:
    from .numerics import bank_id, real_array, signal_of_units, top_matches, unit_rows, VALUE_LIMIT
else:
    from numerics import bank_id, real_array, signal_of_units, top_matches, unit_rows, VALUE_LIMIT
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import make_data,queries_for,state_update
OUT=Path(__file__).resolve().parent/'data'
OUT.mkdir(exist_ok=True)
D,P,Q=32,16,128
NS=(128,512,2048)
SIG=(0.,.4,1.)
ALPHA=(0.,.8)
DEV=list(range(731000,731016))
TEST=list(range(931000,931064))
def mse(x): return float(np.mean(x*x))
def paired(df,cols):
    ans=[]
    for key,g in df.groupby(cols):
        for m in g.columns:
            if not m.startswith('diff_'): continue
            d=g[m].to_numpy()
            h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            ans.append([*key,m[5:],len(d),d.mean(),d.mean()-h,d.mean()+h])
    return pd.DataFrame(ans, columns=cols+['contrast','seeds','gain','low','high'])
def legacy():
    rows=[]
    for n in NS:
        for seed in range(20261023,20261039):
            k,v,ids,z,perm=make_data(seed,n)
            q=queries_for(k,ids,z,0.)
            s=state_update(k,v,.05)
            row=[n,seed]
            for b in [n//2,n//2+10]:
                a=perm[:b]
                j,scores,_,_=top_matches(q@k[a].T,q,k[a])
                j=a[j]
                g=(scores[:,None]>=.75)
                if b==n//2: row.append(mse(q@s+g*(v[j]-k[j]@s)-v[ids]))
                row.append(mse(g*v[j]-v[ids]))
            rows.append(row)
    df=pd.DataFrame(rows,columns=['n','seed','sda','same','budget'])
    for m in ['same','budget']: df['diff_'+m]=df[m]-df.sda
    df.to_csv(OUT/'legacy_matched.csv',index=False)
    print(df.groupby('n').mean())
    print(paired(df,['n']).to_string(index=False))
    paired(df,['n']).to_csv(OUT/'legacy_ci.csv',index=False)
def reservoir(n,b,seed):
    """Record indices only for paired evaluation. One discarded pair at each step."""
    rng=np.random.default_rng([seed,101,n])
    a=np.arange(b)
    discard=np.empty(n-b,dtype=int)
    for i,j in enumerate(rng.integers(0,np.arange(b+1,n+1)),b):
        if j<b: discard[i-b],a[j]=a[j],i
        else: discard[i-b]=i
    assert np.array_equal(np.sort(np.r_[a,discard]),np.arange(n))
    # Couple a nested uniform larger control by uniform sampling from the complement.
    return a,discard,np.r_[a,rng.choice(discard,10,replace=False)]
def dataset(n,seed,alpha):
    k,v,ids,z,_=make_data(seed,n)
    if alpha:
        w=np.random.default_rng([seed,41,n]).normal(size=(D,P))
        v=np.sqrt(alpha)*(k@w)+np.sqrt(1-alpha)*v
    a,lost,c=reservoir(n,n//2,seed)
    qs=np.vstack([queries_for(k,ids,z,sigma) for sigma in SIG])
    t=np.tile(ids,len(SIG))
    return k,v,a,lost,c,qs,t
def match(k,q,a):
    x=k[a]
    j,s,gap,_=top_matches(q@x.T,q,x)
    return a[j],s,gap
def gate(score,gap,params):
    w,tau,h=params
    x=score+w*gap-tau
    return (x>=0).astype(float) if not h else expit(x/h)
def curve(n,seed,alpha):
    k,v,a,lost,c,q,t=dataset(n,seed,alpha)
    j,s,gap=match(k,q,a)
    base=state_update(k,v,.05)
    f=q@base
    y=v[t]
    z=v[j]
    g=(s>=.75)[:,None]
    yield ('v0',0,0,0),mse(f-y+g*(z-k[j]@base))
    yield ('direct',0,0,0),mse(f-y+g*(z-f))
    for label,i in [('sda',a),('kv',c)]:
        j,s,gap=match(k,q,i)
        F=f if label=='sda' else np.zeros_like(f)
        u=F-y
        r=v[j]-F
        d1=2*np.mean(u*r,axis=1)
        d2=np.mean(r*r,axis=1)
        a0=mse(u)
        for w in [0.,.25,.5,1.]:
            for tau in np.arange(50,91,2):
                for h in [0.,.02,.04,.08]:
                    param=(w,tau/100,h)
                    g=gate(s,gap,param)
                    yield (label,*param),a0+np.mean(g*(d1+g*d2))
def develop():
    import itertools
    df=pd.DataFrame([(n,a,sd,*p,m) for n,a,sd in itertools.product(NS,ALPHA,DEV)
                     for p,m in curve(n,sd,a)],columns=['n','alpha','seed','model','w','tau','h','mse'])
    scores=df.groupby(['n','alpha','model','w','tau','h'],as_index=False).mse.mean()
    scores.to_csv(OUT/'gate_grid.csv',index=False)
    pars={}
    for (n,a,m),z in scores.groupby(['n','alpha','model']):
        r=z.loc[z.mse.idxmin()]
        print(n,a,m,r.mse,r.w,r.tau,r.h)
        if m in ['sda','kv']:pars[f'{n}-{a}-{m}']=[r.w,r.tau,r.h]
    (OUT/'gates.json').write_text(json.dumps(pars,indent=2))
if __name__=='__main__' and 'gate' in sys.argv:
    legacy()
    develop()

RATES=[.01,.02,.04,.05,.08,.12,.15,.2,.3,.45,.6,.8,1.]
LAMS=[.01,.05,.1,.25,.5,1.,2.,4.,8.,16.,32.,64.,128.,512.,None]
def gate_read(k,v,i,q,params):
    j,s,gap=match(k,q,i)
    g=gate(s,gap,params)[:,None]
    return j,g,g*v[j]
def ridge(k,v,a,reg,prior):
    if reg is None: return prior
    x=k[a]
    return np.linalg.solve(x.T@x+reg*np.eye(D),x.T@v[a]+reg*prior)
def rate_grid(data,gates,n,alpha):
    k,v,a,lost,c,q,t=data
    for model,i in [('all',a),('miss',a),('ridge',c)]:
        method='kv' if model=='ridge' else 'sda'
        j,g,z=gate_read(k,v,i,q,gates[f'{n}-{alpha}-{method}'])
        for par in (LAMS if model=='ridge' else RATES):
            if model=='ridge':
                state=ridge(k,v,c,par,np.zeros((D,P)))
            elif model=='all': state=state_update(k,v,par)
            else: state=state_update(k[lost],v[lost],par)
            yield (model,par if par is not None else -1.), mse(z+(1-g)*(q@state)-v[t])
def optimize(grid,suffix):
    gates=json.loads((OUT/'gates.json').read_text())
    rows=[]
    for n in NS:
        for alpha in ALPHA:
            for sd in DEV:
                for (m,par),value in grid(dataset(n,sd,alpha),gates,n,alpha):
                    rows.append([n,alpha,sd,m,par,value])
    df=pd.DataFrame(rows,columns=['n','alpha','seed','model','par','mse'])
    scores=df.groupby(['n','alpha','model','par'],as_index=False).mse.mean()
    scores.to_csv(OUT/(suffix+'_grid.csv'),index=False)
    pars={}
    for (n,a,m),z in scores.groupby(['n','alpha','model']):
        r=z.loc[z.mse.idxmin()]
        print(n,a,m,r.mse,r.par)
        pars[f'{n}-{a}-{m}']=None if r.par==-1 else r.par
    (OUT/(suffix+'.json')).write_text(json.dumps(pars,indent=2))
if __name__=='__main__' and 'rate' in sys.argv:
    optimize(rate_grid,'rates')

def fit_grid(data,gates,n,alpha):
    k,v,a,lost,c,q,t=data
    j,g,z=gate_read(k,v,a,q,gates[f'{n}-{alpha}-sda'])
    params=json.loads((OUT/'rates.json').read_text())
    m=state_update(k[lost],v[lost],params[f'{n}-{alpha}-miss'])
    for par in LAMS:
        S=ridge(k,v,a,par,m)
        yield ('prior',par if par is not None else -1.),mse(z+(1-g)*(q@S)-v[t])
def bank(n,alpha,params,data):
    k,v,a,lost,c,q,t=data
    m=state_update(k[lost],v[lost],params[f'{n}-{alpha}-miss'])
    S=ridge(k,v,a,params[f'{n}-{alpha}-prior'],m)
    U=ridge(k,v,c,params[f'{n}-{alpha}-ridge'],np.zeros((D,P)))
    return [(a,m),(a,S),(c,U)]
def config(names=('gates','rates','fit')):
    d={}
    for name in names: d.update(json.loads((OUT/(name+'.json')).read_text()))
    return d
def refine():
    from itertools import product
    pars=config()
    rows=[]
    params=np.array(list(product([0.,.25,.5,1.],np.arange(45,91,2)/100,[.01,.02,.04,.08,.12])))
    for n,alpha in product(NS,ALPHA):
        for seed in DEV:
            data=dataset(n,seed,alpha)
            k,v,a,lost,c,q,t=data
            for method,(i,state) in zip(['M','P','K'],bank(n,alpha,pars,data)):
                j,s,gap=match(k,q,i)
                w,tau,h=params.T
                G=expit((s[None,:]+w[:,None]*gap[None,:]-tau[:,None])/h[:,None])
                F=q@state
                y=v[t]
                r=v[j]-F
                err=mse(F-y)+(G@(2*np.mean((F-y)*r,axis=1))+G**2@np.mean(r**2,axis=1))/len(y)
                rows.extend([[n,alpha,method,*p,e] for p,e in zip(params,err)])
    scores=pd.DataFrame(rows,columns=['n','alpha','model','w','tau','h','mse']).groupby(['n','alpha','model','w','tau','h'],as_index=False).mse.mean()
    scores.to_csv(OUT/'refine_grid.csv',index=False)
    out={}
    for (n,a,m),z in scores.groupby(['n','alpha','model']):
        r=z.loc[z.mse.idxmin()]
        print(n,a,m,r.mse,r.w,r.tau,r.h)
        out[f'{n}-{a}-{m}']=[r.w,r.tau,r.h]
    (OUT/'refine.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__' and 'fit' in sys.argv:
    optimize(fit_grid,'fit')
    refine()

def signal(k,v):
    """Unbiased for the linear component variance, using only retained data."""
    return signal_of_units(unit_rows(k),v)
def pick(k,v,i):
    return bank_id(signal(k[i],v[i]))
def final_rate(data,params,n,alpha):
    k,v,a,lost,c,q,t=data
    m=state_update(k[lost],v[lost],params[f'{n}-{alpha}-miss'])
    for method,i,prior in [('K',c,np.zeros((D,P))),('P',a,m)]:
        j,g,z=gate_read(k,v,i,q,params[f'{n}-{alpha}-{method}'])
        for par in LAMS:
            S=ridge(k,v,i,par,prior)
            yield ('final'+method,par if par is not None else -1.),mse(z+(1-g)*(q@S)-v[t])
if __name__=='__main__' and 'lock' in sys.argv:
    frozen=config(('gates','rates','fit','refine'))
    optimize(lambda data,g,n,a:final_rate(data,frozen,n,a),'final')
    frozen.update(config(('final',)))
    (OUT/'locked.json').write_text(json.dumps(frozen,sort_keys=True,indent=2))

def online(k,v,seed,pars):
    """One pass. B slots, one d x p matrix. After sealing, replace it in place."""
    n=len(k); b=n//2
    k=unit_rows(k)
    v=real_array(v)
    if np.max(np.abs(v))>VALUE_LIMIT:
        raise ValueError(f'Value magnitude exceeds {VALUE_LIMIT:g}')
    X=k[:b].copy(); V=v[:b].copy()
    alpha=bank_id(signal_of_units(X,V))
    pre=f'{n}-{alpha}-'
    beta=pars[pre+'miss']
    S=np.zeros((D,P))
    rng=np.random.default_rng([seed,101,n])
    for i in range(b,n):
        j=rng.integers(i+1)
        x,y=(X[j],V[j]) if j<b else (k[i],v[i])
        S+=beta*np.outer(x,y-x@S)
        if j<b: X[j],V[j]=k[i],v[i]
    lam=pars[pre+'finalP']
    if lam is not None:
        S[:]=np.linalg.solve(X.T@X+lam*np.eye(D),X.T@V+lam*S)
    assert X.nbytes+V.nbytes+S.nbytes==8*(b*(D+P)+D*P)
    return X,V,S,pars[pre+'P']

def run_test(n,seed,alpha,pars):
    data=dataset(n,seed,alpha)
    k,v,a,lost,c,q,t=data
    _,_,ids,z,_=make_data(seed,n)
    q=np.vstack([q,queries_for(k,ids,z,1.5)])
    t=np.r_[t,ids]
    y=v[t]
    chosen=pick(k,v,np.arange(n//2))
    pre=f'{n}-{chosen}-'
    get=lambda s:pars[pre+s]
    S=state_update(k,v,.05)
    sall=state_update(k,v,get('all'))
    same=state_update(k,v,get('miss'))
    m=state_update(k[lost],v[lost],get('miss'))
    mb=state_update(k[lost],v[lost],.05)
    sp=ridge(k,v,a,get('finalP'),m)
    sk=ridge(k,v,c,get('finalK'),np.zeros((D,P)))
    X,V,SP,param=online(k,v,seed,pars)
    assert np.array_equal(X,unit_rows(k[a])) and np.array_equal(V,v[a]) and np.allclose(sp,SP,rtol=0,atol=1e-12)
    assert k[c].nbytes+v[c].nbytes<=X.nbytes+V.nbytes+SP.nbytes
    j,s,gap=match(k,q,a)
    u,h,hgap=match(k,q,c)
    g=gate(s,gap,get('sda'))[:,None]
    gp=gate(s,gap,param)[:,None]
    gk=gate(h,hgap,get('K'))[:,None]
    g0=(s>=.75)[:,None]
    mix=lambda f,z,g:g*z+(1-g)*f
    pred={'R0':q@S+g0*(v[j]-k[j]@S),
          'direct':mix(q@S,v[j],g0*1.),
          'R1':mix(q@S,v[j],g),
          'R1t':mix(q@sall,v[j],g),
          'discard05':mix(q@mb,v[j],g),
          'sameRate':mix(q@same,v[j],g),
          'R2':mix(q@m,v[j],g),
          'M':mix(q@m,v[j],gate(s,gap,get('M'))[:,None]),
          'P':mix(q@sp,v[j],gp),
          'K':mix(q@sk,v[u],gk),
          'KV':gate(h,hgap,get('kv'))[:,None]*v[u],
          'KV75':(h>=.75)[:,None]*v[u]}
    for i,sigma in enumerate((*SIG,1.5)):
        sl=slice(Q*i,Q*(i+1))
        hit=(j[sl]==t[sl])
        held=np.isin(t[sl],a)
        accept=gp[sl,0]>=.5
        yield dict(n=n,seed=seed,alpha=alpha,sigma=sigma,selected=chosen,
          retained=held.mean(),rank_one=hit.mean(),correct_accept=(hit&accept).mean(),
          false_accept=(~hit&accept).mean(),reject=(~accept).mean(),
          avg_gate=gp[sl].mean(),kv_gate=gk[sl].mean(),
          **{key:mse(z[sl]-y[sl]) for key,z in pred.items()})
def full():
    rows=[]
    for seed in TEST:
        k,v,ids,z,_=make_data(seed,512)
        q=queries_for(k,ids,z,1.)
        s=state_update(k,v,.05)
        scores=q@k.T
        j,best,_,_=top_matches(scores,q,k)
        g=(best[:,None]>=.75)
        w=np.exp(32*(scores-scores.max(1)[:,None])); w/=w.sum(1,keepdims=True)
        rows.append([seed,g.mean(),(j==ids).mean(),mse(q@s+g*(v[j]-k[j]@s)-v[ids]),
                     mse(v[j]-v[ids]),mse(w@v-v[ids])])
    df=pd.DataFrame(rows,columns=['seed','accept','hit','R0','nearest','softmax'])
    df.to_csv(OUT/'full.csv',index=False)
    print(df.mean())
def test():
    import itertools
    assert not set(DEV)&set(TEST)
    pars=json.loads((OUT/'locked.json').read_text())
    df=pd.DataFrame(row for n in NS for alpha in ([0.,.4,.8] if n==512 else ALPHA) for sd in TEST
                    for row in run_test(n,sd,alpha,pars))
    assert len(df)==7*len(TEST)*4 and np.isfinite(df.values).all()
    for x,y in [('K','P'),('R0','P'),('KV','P'),('sameRate','R2'),('M','P'),('R1t','R2'),('R1','discard05')]:
        df['diff_'+x+'_'+y]=df[x]-df[y]
    df.to_csv(OUT/'test.csv',index=False)
    df.groupby(['n','alpha','sigma']).mean().to_csv(OUT/'test_mean.csv')
    paired(df,['n','alpha','sigma']).to_csv(OUT/'secondary.csv',index=False)
    main=df[df.alpha.isin(ALPHA)&df.sigma.isin(SIG)].groupby(['n','alpha','seed'],as_index=False).mean()
    avg=main.groupby(['n','alpha']).mean()
    print(avg[['R0','R1','R1t','sameRate','R2','M','P','KV','K','selected']].to_string())
    avg.to_csv(OUT/'means.csv')
    contrasts=paired(main,['n','alpha'])
    contrasts.to_csv(OUT/'contrasts.csv',index=False)
    prime=contrasts.loc[contrasts.contrast=='K_P'].copy()
    p=[]
    for _,grp in main.groupby(['n','alpha']):
        d=grp.diff_K_P
        p.append(2*t.sf(abs(d.mean()/d.std(ddof=1))*np.sqrt(len(d)),len(d)-1))
    prime['p']=p
    prime=prime.sort_values('p')
    prime['holm']=np.minimum(1,np.maximum.accumulate(prime.p*np.arange(len(p),0,-1)))
    print(prime.to_string(index=False))
    prime.sort_values(['n','alpha']).to_csv(OUT/'primary.csv',index=False)
    full()
if __name__=='__main__' and 'test' in sys.argv:
    test()
