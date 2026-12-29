"""Refit KV-window and KV-null-ridge for the same 50:50 uniform/recent loss."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'

import json
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from research.adaptive.controls import predict, COLS
from research.adaptive.data import alphas, bits, caps, dev, sample, seeds
from research.precision.memory import Layout, expand, ridge, store, unit

D = Path(__file__).resolve().parent
S = (1.,4.,8.,12.,16.,24.,32.,48.,64.)
T = (0.,.45,.5,.55,.575,.6,.625,.65,.675,.7,.75,.8)
R = (0.,-.125,-.25,-.5,-1.,-2.,-16.,-128.)
METHODS = ('KV-window','KV-null-ridge')
GRID = {METHODS[0]: [(sc,None,None) for sc in S], METHODS[1]: list(product(S,T,R))}
BUDGETS = {(c,b):Layout(512,1024*c,b,32,'K') for c,b in product(caps,bits)}


def losses(m,q,target,x,y,state):
    scores = q @ x.T
    peak = scores.max(1,keepdims=True)
    if m == 'KV-null-ridge':
        f = np.stack([q @ ridge(x,y,state,r) for r in R]).astype(float)
    a = []
    for sc in S:
        z = np.exp(sc*(scores-peak))
        den = z.sum(1,keepdims=True)
        v = (z/den) @ y
        u = v - target
        if m == 'KV-window':
            a.append(np.mean(u*u))
        else:
            # Exact quadratic in the probability assigned to the extra candidate.
            logz = (sc*peak+np.log(den)).astype(float)
            prob = 1/(1+np.exp(logz.T-sc*np.asarray(T)[:,None]))
            dv = f-v
            linear = 2*np.mean(dv*u,axis=2)
            quad = np.mean(dv*dv,axis=2)
            a.append(np.mean(u*u)+(prob @ linear.T + (prob*prob) @ quad.T)/len(q))
    return np.asarray(a).ravel()


def evaluate(args):
    seed, plans = args
    fitting = plans is None
    rows, dev_loss = [], {}
    for alpha in alphas:
        k,v,j,Q,Y,_ = sample(seed,alpha)
        q = unit(Q[:768] if fitting else Q)
        cache = {}
        for (c,b),s in BUDGETS.items():
            for m in METHODS:
                key = (m,c,b)
                # Saturated capacities store the same complete archive.
                cache_key = (m,s.size,b) if fitting else (m,s.size,b,plans[key]['ix'])
                if cache_key not in cache:
                    if m == 'KV-window' and s.b < 512:
                        layout = Layout(s.b, s.cap, b, 32, 'K')
                        buf = store(layout, k[-s.b:], v[-s.b:], np.arange(s.b), 0.)
                    else:
                        layout = s
                        buf = store(s,k,v,j,0.)
                    assert buf.nbytes == s.size <= c*1024
                    x,y,state = expand(layout,buf)
                    if fitting:
                        a = losses(m,q,Y[:768],x,y,state)
                        if seed == dev[0]:
                            i = int(a.argmin())
                            sc,th,r = GRID[m][i]
                            params = dict(method=m,task='uniform',scale=sc,threshold=th,penalty=r)
                            p = predict(params,q,x,y,state)
                            assert abs(a[i]-np.mean((p-Y[:768])**2)) < 1e-12
                    else:
                        p = predict(plans[key],q,x,y,state)
                        a = np.mean(((p-Y)**2).reshape(3,-1),axis=1)
                    cache[cache_key] = a
                if fitting:
                    dev_loss[key] = dev_loss.get(key,0.) + cache[cache_key]/len(alphas)
                else:
                    for task,e in zip(['uniform','recent','early'],cache[cache_key],strict=True):
                        rows.append([seed,alpha,c,b,m,task,s.size,float(e)])
    return dev_loss if fitting else rows


def main():
    start = monotonic()
    with get_context('fork').Pool(2) as pool:
        results = pool.map(evaluate,[(seed,None) for seed in dev])
        plans = {}
        for key in results[0]:
            m,c,b = key
            a = np.mean([trial[key] for trial in results],axis=0)
            i = int(a.argmin())
            sc,th,r = GRID[m][i]
            plans[key] = dict(method=m,cap=c,bits=b,bytes=BUDGETS[c,b].size,
                              task='mixed',ix=i,scale=sc,threshold=th,penalty=r,dev_mse=float(a[i]))
        assert len(plans) == 48
        (D/'mixed_policies.json').write_text(json.dumps(list(plans.values()),indent=1,allow_nan=False)+'\n')
        print('Froze',len(plans),'policies after',round(monotonic()-start,1),'s',flush=True)
        rows = []
        for i,group in enumerate(pool.imap(evaluate,[(seed,plans) for seed in seeds]),1):
            rows.extend(group)
            if i % 32 == 0:
                print(i,'/',len(seeds),round(monotonic()-start,1),'s',flush=True)
    df = pd.DataFrame(rows,columns=COLS)
    assert len(df) == len(plans)*len(alphas)*len(seeds)*3
    assert (df.bytes <= 1024*df.cap).all() and np.isfinite(df.mse).all()
    assert not df.duplicated(COLS[:6]).any()
    # Where uniform and mixed select exactly the same parameters, replay must agree.
    frozen = json.loads((D/'policies.json').read_text())
    matches = {(p['method'],p['cap'],p['bits']) for p in frozen if p['method'] in METHODS
               and p['task']=='uniform' and all(plans[p['method'],p['cap'],p['bits']].get(k)
               == p.get(k) for k in ('scale','threshold','penalty'))}
    old = pd.read_csv(D/'test.csv.gz',float_precision='round_trip')
    joined = df.merge(old,on=COLS[:-1],validate='1:1')
    assert len(joined) == len(df)
    mask = pd.MultiIndex.from_frame(joined[['method','cap','bits']]).isin(matches)
    assert mask.sum() == len(matches)*len(seeds)*len(alphas)*3
    np.testing.assert_array_equal(joined.mse_x[mask],joined.mse_y[mask])
    print('Reproduced',mask.sum(),'rows for the',len(matches),'unaltered policies.')
    df.to_csv(D/'mixed.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('Rows:',len(df),'seconds:',round(monotonic()-start,1))


if __name__ == '__main__':
    main()
