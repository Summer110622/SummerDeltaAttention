"""History versus independent mixture. Fixed equal prior odds, no extra fit."""
if __package__:
    from .history import *
else:
    from history import *
from scipy.special import logsumexp
FRESH=range(997000,997032)
def robust(q,X,V,S,n,sc):
    scores=q@X.T
    slots,_,_,exact=top_matches(scores,q,X)
    m=n-len(X)
    L=[np.exp(np.interp(scores,*table(s))) for s in NOISE[1:]]
    Z=np.column_stack([np.full(len(q),m)]+[l.sum(1)+m for l in L])
    e=np.log(Z/n)
    e[exact]=[0.,-1e3,-1e3,-1e3]
    # At t use only observations max(0,t-H),...,t-1.
    def past(x):
        cs=np.vstack([np.zeros(x.shape[1]),np.cumsum(x,axis=0)])
        pos=np.arange(len(q))
        return cs[pos]-cs[np.maximum(pos-H,0)]
    s=past(e)
    share=logsumexp(s,axis=1)-np.log(4)
    iid=past(logsumexp(e,axis=1,keepdims=True)-np.log(4)).ravel()
    prob=expit(share-iid)[:,None]
    pi=prob*softmax(s,axis=1)+(1-prob)/4.
    hit=sum(l*pi[:,j+1,None] for j,l in enumerate(L))
    den=(pi*Z).sum(1,keepdims=True)
    out=(hit/den)@V+(m/den)*(pi@sc)[:,None]*(q@S)
    out[exact]=V[slots[exact]]
    return out,prob.mean()
def benchmark():
    assert not set(FRESH)&set([*DEV,*TEST,*TRAIN,*EVAL,*SEEDS])
    pars=json.loads((OUT/'locked.json').read_text())
    scales=json.loads((OUT/'scales.json').read_text())
    rows=[]
    for n in NS:
        for a in ALPHA:
            for sd in FRESH:
                k,v,ids,z,systems=signal_states(n,a,sd,pars)
                chosen=pick(k,v,np.arange(n//2))
                mixed=np.random.default_rng([sd,717]).choice(NOISE,Q)
                for sig in (*NOISE,-1.):
                    noise=mixed if sig<0 else np.full(Q,sig)
                    q=queries_for(k,ids,z,noise[:,None])
                    vals=[]
                    for idx,S,par,name in systems:
                        sc=np.array([scales[f'{n}-{chosen}-{name}-{s}'] for s in NOISE])
                        X,V=k[idx],v[idx]
                        adaptive,blind=adapt(q,X,V,S,n,sc)
                        safe,wt=robust(q,X,V,S,n,sc)
                        if sd==FRESH[0]:
                            first,_=robust(q[:70],X,V,S,n,sc)
                            np.testing.assert_allclose(first,safe[:70],atol=2e-12)
                        vals.extend([mse(adaptive-v[ids]),mse(blind-v[ids]),mse(safe-v[ids]),wt])
                    rows.append([n,a,sd,sig,*vals])
    df=pd.DataFrame(rows,columns=['n','alpha','seed','sigma','historyP','blindP','mixP','weightP','historyK','blindK','mixK','weightK'])
    df['diff_base']=df.blindP-df.mixP
    df['diff_hist']=df.historyP-df.mixP
    df['diff_cap']=df.mixK-df.mixP
    assert len(df)==960 and np.isfinite(df.values).all()
    df.to_csv(OUT/'robust.csv',index=False)
    df.groupby(['n','alpha','sigma']).mean().to_csv(OUT/'robust_means.csv')
    avg=df.groupby(['sigma','seed'],as_index=False).mean()
    avg.groupby('sigma').mean().to_csv(OUT/'robust_pool.csv')
    paired(avg,['sigma']).to_csv(OUT/'robust_ci.csv',index=False)
    print(avg.groupby('sigma').mean().round(6).to_string())
    print(paired(avg,['sigma']).to_string(index=False))
if __name__=='__main__': benchmark()
