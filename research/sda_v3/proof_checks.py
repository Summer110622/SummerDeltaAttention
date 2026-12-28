"""Exact rational and finite enumeration checks for SDA v2. Not a proof assistant."""
from fractions import Fraction as F
from collections import defaultdict
from itertools import combinations, product
import json, numpy as np, sys, pathlib, sympy as s
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]))
from summer_delta_attention import SummerDeltaAttention, SummerDeltaAttentionPlus

result={}
# Exact symbolic expansion: same-key residual, cross-talk and energy identity.
a,b,x,y,v,w,beta=s.symbols('a b x y v w beta',real=True)
k=s.Matrix([a,b]); q=s.Matrix([x,y]); state=s.Matrix([v,w]); target=s.Symbol('z',real=True)
err=target-(k.T*state)[0]
up=state+beta*k*err
assert s.expand(target-(k.T*up)[0]-(1-beta*(k.T*k)[0])*err)==0
assert s.expand((q.T*(up-state))[0]-beta*(q.T*k)[0]*err)==0
diff=s.expand((up.T*up)[0]-(state.T*state)[0]-2*beta*err*(k.T*state)[0]-beta**2*err**2*(k.T*k)[0])
assert diff==0
result['symbolic_identities']=3

# Exact rational sequential/chunk equality on nonunit as well as unit keys.
rng=np.random.default_rng(20261228); n=0
for trial in range(120):
 d=int(rng.integers(1,5)); t=int(rng.integers(1,7)); vdim=int(rng.integers(1,4))
 K=s.Matrix(t,d,[s.Rational(int(x),3) for x in rng.integers(-3,4,size=t*d)])
 V=s.Matrix(t,vdim,[s.Rational(int(x),5) for x in rng.integers(-5,6,size=t*vdim)])
 S=s.Matrix(d,vdim,[s.Rational(int(x),4) for x in rng.integers(-3,4,size=d*vdim)])
 rate=s.Rational(int(rng.integers(1,6)),5)
 seq=S
 for i in range(t):
  r=K[i,:]; seq=seq+rate*r.T*(V[i,:]-r*seq)
 G=K*K.T; L=s.eye(t)+rate*s.Matrix(t,t,lambda i,j:G[i,j] if i>j else 0)
 U=L.inv()*rate*(V-K*S); assert seq==S+K.T*U
 n+=1
result['rational_chunk_cases']=n
# Enumerate exact reservoir probability mass for all B <= n <= 8.
checks=0
for B in range(0,5):
 for N in range(B,9):
  dist={tuple(range(B)):F(1)}
  for i in range(B,N):
   nxt=defaultdict(F)
   for slots,p in dist.items():
    for j in range(i+1):
     t=list(slots)
     if j<B:t[j]=i
     nxt[tuple(sorted(t))]+=p/F(i+1)
   dist=nxt
  sets=list(combinations(range(N),B)); assert set(dist)==set(sets) and all(p==F(1,len(sets)) for p in dist.values())
  checks+=1
result['exact_reservoir_distributions']=checks

# Orthogonal overwrite, non-orthogonal destructive interference, wrong gate.
m=SummerDeltaAttention(2,1,capacity=2,beta=1,threshold=.75)
m.write([1,0],[3]);m.write([0,1],[7]); assert np.allclose(m.read([1,0]),[3]);m.write([1,0],[9]);assert m.archive_size==2 and np.allclose(m.read([1,0]),[9])
m0=SummerDeltaAttention(2,1,capacity=0,beta=1)
m0.write([1,0],[1]);m0.write([3,4],[0])
assert np.allclose(m0.read([1,0]),[.64])
# Same exact-key soft mix can differ from target, as finite softmax gives >0 weight to other key.
m2=SummerDeltaAttentionPlus(2,1,capacity=2,bits=None,beta=1,top_m=2,gated=False,softmax_scale=1)
m2.write([1,0],[1]);m2.write([0,1],[0]); assert 0<m2.read([1,0])[0]<1
# Exact capacity and storage accounting with d=64 int4.
assert SummerDeltaAttentionPlus.entry_bytes(64,64,4,np.float32,exact_identity=True)==328
assert SummerDeltaAttentionPlus.entry_bytes(64,64,4,np.float32,exact_identity=False)==80
result['implementation_witnesses']=6
# finite quantized direction error inequality under exact ideal scale and no clipping beyond range
trials=0; max_violation=0.
for bits in [2,4,8]:
 Q=(1<<(bits-1))-1
 for d in [1,2,8,64]:
  for _ in range(128):
   x=rng.normal(size=d);x/=np.linalg.norm(x); sc=np.max(np.abs(x))/Q
   z=np.rint(x/sc)*sc; zz=z/np.linalg.norm(z); e=np.linalg.norm(z-x)
   assert e<=np.sqrt(d)*sc/2+1e-12
   assert np.linalg.norm(zz-x)<=2*e+1e-12
   trials+=1
result['ideal_quantization_cases']=trials
# finite randomized equivalence scalar/batch and rejection/gate details
count=0;max_abs=0.
for seed in range(10):
 rr=np.random.default_rng(seed)
 mm=SummerDeltaAttention(8,4,capacity=31,beta=.3,threshold=.65,seed=seed)
 for k,v in zip(rr.normal(size=(80,8)),rr.normal(size=(80,4))):mm.write(k,v)
 qs=rr.normal(size=(64,8)); a=np.stack([mm.read(q) for q in qs]);b=mm.read_batch(qs,batch_size=13,archive_block_size=7)
 d=float(np.max(np.abs(a-b)));assert d<1e-10
 max_abs=max(max_abs,d);count+=len(qs)
result['batch_queries']=count;result['batch_max_abs_error']=max_abs
(P/'data/proof-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
