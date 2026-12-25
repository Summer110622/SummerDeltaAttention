"""Compare fixed-capacity timing, logical budgets, retained-target recall and rewrites.

Synthetic task only; no claim about language quality, process RSS or GPU speed.
Run on CPU: OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/compact_identity_benchmark.py
"""
import json
import time
import numpy as np
from summer_delta_attention import SummerDeltaAttentionPlus as Plus
from research.plus_equal_memory import make_task, unit

def filled(keys,values,*,seed,bits,capacity,exact):
    m=Plus(64,64,capacity=capacity,bits=bits,seed=seed,
           dtype=np.float32,exact_identity=exact)
    start=time.perf_counter()
    for k,v in zip(keys,values):
        m.write(k,v)
    return m,time.perf_counter()-start

def accuracy(m,keys,values,queries,target):
    # Independently identify each archived source row via the stored identity.
    # Abort rather than silently count ambiguous identity keys.
    all_keys=[m._unit(k,64) for k in keys]
    if m.exact_identity:
        source=[k.tobytes() for k in all_keys]
        kept=[k.tobytes() for k in m._identity[:m.archive_size]]
    else:
        source=[int(m._fingerprint(k)) for k in keys]
        kept=[int(k) for k in m._identity[:m.archive_size]]
    if len(set(source))!=len(source) or len(set(kept))!=len(kept):
        raise RuntimeError("ambiguous identity in synthetic benchmark")
    mapping={k:i for i,k in enumerate(source)}
    retained=np.isin(target,[mapping[k] for k in kept])
    start=time.perf_counter()
    out=np.stack([m.read(q) for q in queries])
    read=time.perf_counter()-start
    predictions=(unit(out)@unit(values).T).argmax(1)
    correct=predictions==target
    return {'correct':int(correct.sum()),'queries':len(target),
            'retained_correct':int((correct&retained).sum()),'retained_total':int(retained.sum()),
            'evicted_correct':int((correct&~retained).sum()),'evicted_total':int((~retained).sum()),
            'archived':m.archive_size,'logical_bytes':m.bytes_of_state_and_archive+m.bytes_of_index,
            'allocated_array_bytes':m.allocated_array_bytes,
            'read_seconds_including_index':read}

def rewrites():
    rows=[]
    for input_dtype in (np.float32,np.float64):
        for dtype in (np.float32,np.float64):
            for bits in (4,8):
                for exact in (True,False):
                    rng=np.random.default_rng(97)  # independent of initial exploratory run
                    misses=wrong=merges=0
                    for _ in range(600):
                        k=rng.normal(size=64).astype(input_dtype);s=input_dtype(rng.uniform(.01,100))
                        m=Plus(64,1,bits=bits,capacity=4,dtype=dtype,
                               exact_identity=exact,gated=False)
                        m.write(k,[1]);m.write(s*k,[9])
                        misses+=m.archive_size!=1
                        wrong+=not np.allclose(m.read(k),[9],rtol=1e-5)
                    for _ in range(100):
                        a=rng.normal(size=64);a/=np.linalg.norm(a)
                        b=rng.normal(size=64);b-=a*(a@b);b/=np.linalg.norm(b)
                        m=Plus(64,1,bits=bits,capacity=4,dtype=dtype,exact_identity=exact)
                        m.write(a.astype(input_dtype),[1]);m.write((a+.001*b).astype(input_dtype),[9])
                        merges+=m.archive_size!=2
                    rows.append({'input_dtype':np.dtype(input_dtype).name,'dtype':np.dtype(dtype).name,
                                 'bits':bits,'exact':exact,'seed':97,
                                 'scaled_rewrite_trials':600,'missed_overwrites':int(misses),
                                 'wrong_latest_reads':int(wrong),'distinct_trials':100,'false_merges':int(merges)})
    return rows

def main():
    result={'budget':[],'timing':[],'rewrites':rewrites()}
    for seed in (0,1):
        keys,values,queries,target=make_task(16384,128,.3,seed)
        for budget in (272,2064):
            for bits in (4,8):
                for exact in (True,False):
                    cap=Plus.capacity_for_budget(budget*1024,64,64,bits=bits,dtype=np.float32,
                                                 exact_identity=exact)
                    m,elapsed=filled(keys,values,seed=seed,bits=bits,capacity=cap,exact=exact)
                    row={'seed':seed,'budget_kib':budget,'bits':bits,'exact':exact,'capacity':cap,
                         'write_seconds':elapsed,**accuracy(m,keys,values,queries,target)}
                    assert row['logical_bytes']<=budget*1024
                    result['budget'].append(row)
    for cap in (768,6255):
        for rep in (0,1,2):
            keys,values,_,_=make_task(16384,1,.3,rep)
            # Alternate run order to reduce systematic timing bias.
            for exact in ((True,False) if rep%2==0 else (False,True)):
                m,elapsed=filled(keys,values,seed=rep,bits=4,capacity=cap,exact=exact)
                result['timing'].append({'capacity':cap,'seed':rep,'exact':exact,
                                         'write_seconds':elapsed,'archived':m.archive_size,
                                         'allocated_array_bytes':m.allocated_array_bytes})
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
