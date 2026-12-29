"""Small reproducible example. Run python -m research.adaptive.example."""
from .model import AdaptiveSDA,load_policy
from .data import sample
from pathlib import Path
import numpy as np
def main():
    seed=7300000
    k,v,j,q,truth,_=sample(seed,.8)
    for b in (32,8,4):
        p=load_policy(8,b,profile='mix',method='WDN')
        m=AdaptiveSDA(p,seed=[seed,203,512])
        for start in range(0,len(k),32):
            m.extend(k[start:start+32],v[start:start+32])
        pred=m.read(q[:768])
        print('bits',b,'retained',p['retained'],'window',p['window'],
              'payload bytes',m.snapshot().nbytes,'allocated',m.bank.allocated_bytes,
              'mse',float(np.mean((pred-truth[:768])**2)))
if __name__=='__main__':main()
