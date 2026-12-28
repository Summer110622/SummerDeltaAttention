"""Second independent evaluation. Blind and known-noise posterior reads."""
if __package__:
    from .study import *
else:
    from study import *
from scipy.special import logsumexp,gammaln
from functools import lru_cache
NOISE=(0.,.4,1.,1.5)
TRAIN=range(802000,802016)
EVAL=range(971000,971064)
@lru_cache(None)
def table(sig):
    # u = radius in units of the Gaussian coordinate standard deviation
    # radial integral on [0,40], 400 midpoint nodes; linear interpolation of log ratios.
    x=np.linspace(-1,1,4001)
    u=(np.arange(400)+.5)*.1
    r=np.sqrt(D)/sig
    logconst=(D/2-1)*np.log(2)+gammaln(D/2)
    y=logsumexp((D-1)*np.log(u)-.5*u**2+x[:,None]*(r*u),axis=1)-.5*r*r-logconst+np.log(.1)
    return x,y
def signal_states(n,a,sd,pars):
    k,v,archive,lost,c,_,_=dataset(n,sd,a)
    _,_,ids,z,_=make_data(sd,n)
    bank_id=pick(k,v,np.arange(n//2))
    get=lambda s:pars[f'{n}-{bank_id}-{s}']
    X,V,S,par=online(k,v,sd,pars)
    U=ridge(k,v,c,get('finalK'),np.zeros((D,P)))
    return k,v,ids,z,[(archive,S,par,'P'),(c,U,get('K'),'K')]
def fit(pars):
    rows=[]
    for n in NS:
        for a in ALPHA:
            for sd in TRAIN:
                k,v,ids,z,systems=signal_states(n,a,sd,pars)
                for s in NOISE:
                    q=queries_for(k,ids,z,s)
                    for idx,S,_,name in systems:
                        mask=~np.isin(ids,idx)
                        f=q[mask]@S
                        rows.append([n,a,s,name,sd,(f*v[ids[mask]]).sum(),(f*f).sum()])
    df=pd.DataFrame(rows,columns=['n','alpha','sigma','model','seed','num','den'])
    df.to_csv(OUT/'scale_fit.csv',index=False)
    agg=df.groupby(['n','alpha','sigma','model'])[['num','den']].sum()
    scales={f'{n}-{a}-{m}-{s}':float(np.clip(row.num/row.den,0,2)) if row.den>0 else 0.
            for (n,a,s,m),row in agg.iterrows()}
    (OUT/'scales.json').write_text(json.dumps(scales,indent=2))
def outputs(q,X,V,S,n,par,sc):
    scores=q@X.T
    j,best,gap,exact=top_matches(scores,q,X)
    g=gate(best,gap,par)[:,None]
    f=q@S
    raw=g*V[j]+(1-g)*f
    exact=exact[:,None]
    out=[np.where(exact,V[j],sc[0]*f)]
    mix=np.zeros_like(scores)
    for s,r in zip(NOISE[1:],sc[1:]):
        L=np.exp(np.interp(scores,*table(s)))
        mix+=L/len(NOISE)
        den=L.sum(1,keepdims=True)+n-len(X)
        out.append((L/den)@V+((n-len(X))/den)*r*f)
    den=mix.sum(1,keepdims=True)+n-len(X)
    blind=(mix/den)@V+((n-len(X))/den)*np.mean(sc)*f
    return raw,np.where(exact,V[j],blind),out
def posterior_test(pars):
    scales=json.loads((OUT/'scales.json').read_text())
    rows=[]
    for n in NS:
        for a in ALPHA:
            for sd in EVAL:
                k,v,ids,z,systems=signal_states(n,a,sd,pars)
                chosen=pick(k,v,np.arange(n//2))
                q=np.vstack([queries_for(k,ids,z,s) for s in NOISE])
                res={}
                for idx,S,par,name in systems:
                    sc=[scales[f'{n}-{chosen}-{name}-{s}'] for s in NOISE]
                    raw,blind,known=outputs(q,k[idx],v[idx],S,n,par,sc)
                    for i,s in enumerate(NOISE):
                        sl=slice(Q*i,Q*(i+1))
                        for mode,arr in [('raw',raw),('blind',blind),('known',known[i])]:
                            res[(s,mode,name)]=mse(arr[sl]-v[ids])
                for s in NOISE:
                    rows.append([n,a,s,sd]+[res[s,mode,m] for mode in ['raw','blind','known'] for m in 'PK'])
    df=pd.DataFrame(rows,columns=['n','alpha','sigma','seed','rawP','rawK','blindP','blindK','knownP','knownK'])
    assert np.isfinite(df.values).all() and len(df)==1536
    for mode in ['raw','blind','known']:df['diff_'+mode]=df[mode+'K']-df[mode+'P']
    df['diff_repair']=df.rawP-df.blindP
    df.to_csv(OUT/'posterior.csv',index=False)
    index=['n','alpha','sigma']
    df.groupby(index).mean().to_csv(OUT/'posterior_means.csv')
    print(df.groupby(index).mean().drop(columns='seed').round(5).to_string())
    paired(df,index).to_csv(OUT/'posterior_ci.csv',index=False)
    avg=df.groupby(['n','alpha','seed'],as_index=False).mean()
    print(avg.groupby(['n','alpha']).mean().round(6).to_string())
    paired(avg,['n','alpha']).to_csv(OUT/'posterior_overall.csv',index=False)
if __name__=='__main__':
    pars=json.loads((OUT/'locked.json').read_text())
    assert not set(EVAL)&set([*DEV,*TEST,*TRAIN])
    if 'fit' in sys.argv: fit(pars)
    if 'test' in sys.argv: posterior_test(pars)
