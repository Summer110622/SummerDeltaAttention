"""Same int4 experiment under equal *allocated persistent array* budgets."""
import json
import numpy as np
from summer_delta_attention import SummerDeltaAttentionPlus as Plus
from research.plus_equal_memory import make_task
from research.compact_identity_benchmark import filled,accuracy

def main():
    rows=[]
    for seed in (0,1):
        keys,values,queries,target=make_task(16384,128,.3,seed)
        for budget in (272,2064):
            for exact in (True,False):
                # The implementation stores int4 codes in int8 arrays.
                # bits=8 budgeting is conservative for the index at cap.
                cap=Plus.capacity_for_budget(budget*1024,64,64,bits=8,dtype=np.float32,
                                             exact_identity=exact)
                m,elapsed=filled(keys,values,seed=seed,bits=4,capacity=cap,exact=exact)
                row={'seed':seed,'allocated_budget_kib':budget,'bits':4,'exact':exact,
                     'capacity':cap,'write_seconds':elapsed,**accuracy(m,keys,values,queries,target)}
                assert row['allocated_array_bytes']<=budget*1024
                rows.append(row)
    print(json.dumps(rows,indent=2,allow_nan=False))

if __name__=='__main__': main()
