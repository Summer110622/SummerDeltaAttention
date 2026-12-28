"""Warm, single-thread CPU costs. Array payload, traced workspace and timing are separate."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

from time import perf_counter_ns, process_time_ns
import gc
import tracemalloc

import numpy as np
import pandas as pd

from .policy import choose, read_selected, write_selected
from .run import BITS, OUT, caps, data


def measure(fn, count):
    result = fn()
    assert np.isfinite(result).all()
    cpu, wall = [], []
    for _ in range(count):
        before = perf_counter_ns()
        t = process_time_ns()
        fn()
        cpu.append((process_time_ns()-t)/1e6)
        wall.append((perf_counter_ns()-before)/1e6)
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(cpu_ms=np.median(cpu), wall_ms=np.median(wall),
                wall_p90_ms=np.quantile(wall,.90), traced_bytes=peak)


def run():
    k, v, draws, q, _ = data(2400000, 512, .8, (1.,))
    rows = []
    for cap in caps(512):
        for bits in BITS:
            for m in ('P','K'):
                s = choose(512, cap, bits, m)
                write = lambda: write_selected(s, k, v, draws)
                buf = write()
                for phase, f in [('store',write),('read',lambda: read_selected(s, buf, q))]:
                    stats = measure(f, 21)
                    rows.append(dict(n=512,cap=cap,bits=bits,method=m,d=s.d,b=s.b,
                                     bytes=buf.nbytes,phase=phase,**stats))
    pd.DataFrame(rows).to_csv(OUT/'profile.csv', index=False)


if __name__ == '__main__':
    run()
