"""Fixed paired streams for the adaptive SDA CPU experiments."""
from research.precision import run
from research.experiment import queries_for, make_data
import numpy as np

caps=(3,4,6,8,12,16,32,96)
bits=(32,8,4)
alphas=(0.,.8)
seeds=tuple(range(6100000,6100064))+tuple(range(6200000,6200064))
dev=tuple(run.DEV)
levels=(0.,.4,1.)
n=512
def sample(seed,alpha):
    k,v,j,q0,y0=run.data(seed,n,alpha,levels)
    _,_,ids,z,_=make_data(seed,n)
    recent=448+ids//8
    early=ids//8
    q=np.vstack([q0]+[queries_for(k,idx,z,s) for idx in (recent,early) for s in levels])
    y=np.vstack((y0,np.tile(v[recent],(3,1)),np.tile(v[early],(3,1))))
    scores=np.sqrt(32.)*(q0@k.T)
    weights=np.exp(scores-scores.max(axis=1,keepdims=True))
    t=(weights/weights.sum(1,keepdims=True))@v
    return k,v,j,q,y,t
