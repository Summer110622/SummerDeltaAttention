"""Read frozen policies on all development seeds at selected settings and replay test probes."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from itertools import product
import json
import pandas as pd
import numpy as np
from scipy.stats import ttest_rel
from .data import sample,dev,alphas
from .revision import RESULTS as D, SEEDS as seeds
from .model import AdaptiveSDA,read,store
def main():
    policies=json.loads((D/'policies.json').read_text())
    records=pd.read_csv(D/'test.csv.gz',float_precision='round_trip')
    # Exercise all ten methods on one stream from each held-out block.
    errors=[]
    for seed,alpha in ((seeds[4],.8),(seeds[-3],0.)):
        k,v,j,q,y,t=sample(seed,alpha)
        subset=records[(records.seed==seed)&(records.alpha==alpha)].set_index(['cap','bits','method','profile','task'])
        for p in policies:
            bank=AdaptiveSDA(p,seed=[seed,203,512])
            for i in range(0,len(k),77):
                bank.extend(k[i:i+77],v[i:i+77])
            buf=bank.snapshot()
            assert buf.nbytes<=bank.bank.allocated_bytes<=p['cap']*1024
            np.testing.assert_array_equal(buf,store(p,k,v,j))
            teacher=p['profile']=='teacher'
            u,target=(q[:384],t) if teacher else (q,y)
            actual=read(p,buf,u)
            loss=((actual-target)**2).reshape(-1,384*16).mean(1)
            tasks=['teacher'] if teacher else ['uniform','recent','early']
            for task,val in zip(tasks,loss):
                row=subset.loc[(p['cap'],p['bits'],p['method'],p['profile'],task)]
                assert row.bytes==buf.nbytes
                errors.append(abs(val-row.mse))
    assert len(errors)==3360 and max(errors)<2e-7
    print('Test replay, MSEs:',len(errors),'maximum absolute difference:',max(errors),flush=True)
    # Explicitly check selected full-model dev losses, independent of the moment identities.
    chosen=[p for p in policies if (p['cap'],p['bits']) in ((3,32),(8,8),(16,4))]
    mse=np.zeros(len(chosen))
    for seed,a in product(dev,alphas):
        k,v,j,q,y,t=sample(seed,a)
        for i,p in enumerate(chosen):
            m=p['profile']
            n=768 if m=='mix' else 384
            z=read(p,store(p,k,v,j),q[:n])
            mse[i]+=np.mean((z-(t if m=='teacher' else y[:n]))**2)
    mse/=len(dev)*len(alphas)
    err=np.abs(mse-np.array([p['dev_mse'] for p in chosen]))
    print('Development replay, configurations:',len(mse),'maximum absolute difference:',max(err),flush=True)
    assert len(mse)==90 and max(err)<2.e-7
    # Verify WDN vs B for both replications directly from raw errors.
    gt=pd.read_csv(D/'paired.csv')
    gt=gt[(gt.method=='WDN')&(gt.comparator=='B')&(gt.block=='all')]
    stats=[]
    for m in ('mix','uniform','teacher'):
        tasks={'mix':['uniform','recent'],'uniform':['uniform'],'teacher':['teacher']}[m]
        sub=records[(records.profile==m)&records.task.isin(tasks)]
        wide=sub.groupby(['cap','bits','seed','method']).mse.mean().unstack()
        for (cap,bits),a in wide.groupby(level=['cap','bits']):
            assert len(a)==128
            row=gt[(gt.metric==m)&(gt.cap==cap)&(gt.bits==bits)].iloc[0]
            diff=a['WDN']-a['B']
            assert abs(row['diff']-diff.mean())<1.e-12
            if diff.std()>1.e-13:
                assert abs(ttest_rel(a['WDN'],a['B']).pvalue-row['p'])<1.e-8
            stats.append(len(a))
    assert len(stats)==72
    print('Verified 72 WDN vs B contrasts on both held-out blocks combined.')
if __name__=='__main__':main()
