"""Check coverage, recompute byte limits and replay location subsets from independent expressions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from research.adaptive.data import alphas, caps, bits, seeds, sample
from research.precision.memory import Layout, store, read, expand, ridge, unit

D = Path(__file__).resolve().parent
F = pd.read_csv(D/'test.csv.gz', float_precision='round_trip')
keys = ['seed','alpha','cap','bits','method','task']
assert not F.duplicated(keys).any()
assert set(F.seed) == set(seeds) and set(F.alpha) == set(alphas)
assert set(F.task) == {'uniform', 'recent', 'early', 'teacher'}
assert set(F.cap) == set(caps) and set(F.bits) == set(bits)
assert np.isfinite(F.mse).all() and (F.mse >= 0).all()
P = {(r['task'],r['method'],r['cap'],r['bits']): r
     for r in json.loads((D/'policies.json').read_text())}
assert len(P) == 246
methods = {'SDA', 'SDA-null', 'KV-null-ridge', 'Archive-fit-ext', 'KV-window', 'Full-softmax'}
assert set(F.method) == methods
groups = F.groupby(['cap','bits','method','task']).bytes.agg(['size','min','max'])
for c in caps:
    for b in bits:
        for m in methods:
            for task in ('uniform','recent','early','teacher'):
                s = P['teacher' if task=='teacher' else 'uniform', m, 0 if m=='Full-softmax' else c, b]
                dk = s['d']*b//8 + 4*(b<32)
                dv = 16*b//8 + 4*(b<32)
                state_bytes = 16*dk if m in ('SDA','SDA-null') else 0
                B = min(512, (c*1024-state_bytes)//(dk+dv))
                idx = (c,b,m,task)
                if m == 'Full-softmax' and B < 512:
                    assert idx not in groups.index
                    continue
                used = state_bytes+B*(dk+dv)
                assert groups.loc[idx].tolist() == [len(seeds)*len(alphas), used, used]
                assert used == s['bytes'] <= c*1024
print('Budget, coverage and finiteness checked:', len(F), 'rows.')
Z = F.set_index(keys)
errors = []
for seed, alpha in [(6100000, 0.), (6200063, .8)]:
    k, v, j, Q, Y, _ = sample(seed, alpha)
    for c, b in [(3,32), (8,8), (12,4), (16,4), (32,8), (96,32)]:
        for m in sorted(methods):
            p = P['uniform',m,0 if m=='Full-softmax' else c,b]
            if p['bytes'] > c*1024:
                continue
            family = 'P' if m in ('SDA','SDA-null') else 'K'
            s = Layout(512,c*1024,b,p['d'],family)
            if m == 'KV-window':
                s = Layout(s.b,c*1024,b,p['d'],family)
            draws = np.arange(s.n) if m in ('KV-window','Full-softmax') else j
            buf = store(s,k[-s.n:],v[-s.n:],draws,p.get('beta',0.))
            x, y, state = expand(s,buf)
            for i, task in enumerate(('recent','early'),1):
                q = Q[i*384:(i+1)*384]
                if m in ('SDA','Archive-fit-ext'):
                    pred = read(s,buf,q,p)
                else:
                    u = unit(q)
                    h = p['scale'] * (u.astype(float) @ x.T)
                    if m in ('SDA-null','KV-null-ridge'):
                        f = u @ ridge(x,y,state,p['penalty'])
                        z = np.c_[h, np.full(len(u),p['threshold'] * p['scale'])]
                        weights = softmax(z,axis=1)
                        pred = weights[:,:-1] @ y + weights[:,-1:] * f
                    else:
                        pred = softmax(h,axis=1) @ y
                mse = np.mean((pred-Y[i*384:(i+1)*384])**2)
                errors.append(abs(mse-Z.loc[(seed,alpha,c,b,m,task),'mse']))
assert max(errors) < 2e-6
print('Independent recency/early checks:', len(errors), 'max absolute MSE difference', max(errors))
