"""Final iteration. Adapt noise weights using only earlier queries of the same stream."""
if __package__:
    from .posterior import *
else:
    from posterior import *
from scipy.special import softmax
H=32
SEEDS=range(991000,991032)

def adapt(q,X,V,S,n,sc):
    scores=q@X.T
    slots,_,_,exact=top_matches(scores,q,X)
    # Evidence for each noise level. Exact hit is an atom under level 0.
    m=n-len(X)
    L=[np.exp(np.interp(scores,*table(s))) for s in NOISE[1:]]
    Z=np.column_stack([np.full(len(q),m)]+[l.sum(1)+m for l in L])
    e=np.log(Z/n)
    e[exact]=[0.,-1e3,-1e3,-1e3]
    c=np.vstack([np.zeros(4),np.cumsum(e,axis=0)])
    pos=np.arange(len(q))
    pi=softmax(c[pos]-c[np.maximum(pos-H,0)],axis=1)
    def read(prior):
        hit=sum(l*prior[:,j+1,None] for j,l in enumerate(L))
        den=(prior*Z).sum(1,keepdims=True)
        out=(hit/den)@V+(m/den)*(prior@sc)[:,None]*(q@S)
        out[exact]=V[slots[exact]]
        return out
    return read(pi),read(np.full_like(pi,.25))

def run():
    assert not set(SEEDS)&set([*DEV,*TEST,*TRAIN,*EVAL])
    pars=json.loads((OUT/'locked.json').read_text())
    scales=json.loads((OUT/'scales.json').read_text())
    rows=[]
    for n in NS:
        for a in ALPHA:
            for sd in SEEDS:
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
                        if sd==SEEDS[0]:
                            _,check,_=outputs(q,X,V,S,n,par,sc)
                            np.testing.assert_allclose(check,blind,atol=2e-12)
                            first,_=adapt(q[:70],X,V,S,n,sc)
                            np.testing.assert_allclose(first,adaptive[:70],atol=2e-12)
                        vals.extend([mse(adaptive-v[ids]),mse(blind-v[ids])])
                    rows.append([n,a,sd,sig,*vals])
    df=pd.DataFrame(rows,columns=['n','alpha','seed','sigma','historyP','blindP','historyK','blindK'])
    df['diff_history']=df.blindP-df.historyP
    df['diff_budget']=df.historyK-df.historyP
    assert len(df)==960 and np.isfinite(df.values).all()
    df.to_csv(OUT/'history.csv',index=False)
    df.groupby(['n','alpha','sigma']).mean().to_csv(OUT/'history_means.csv')
    avg=df.groupby(['sigma','seed'],as_index=False).mean()
    avg.groupby('sigma').mean().to_csv(OUT/'history_pool.csv')
    paired(avg,['sigma']).to_csv(OUT/'history_ci.csv',index=False)
    print(avg.groupby('sigma').mean().round(6))
    print(paired(avg,['sigma']).to_string(index=False))
if __name__=='__main__': run()
