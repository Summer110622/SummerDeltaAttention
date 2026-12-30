# SafeSDA paired synthetic comparisons

From the repository root, run the following command with NumPy (tested on 2.3.5).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.safe_gate.benchmark
```

[Per-seed MSE](seeds.csv) and [means and paired win counts](means.csv)
cover seeds 0–9 for each of 12 configurations. Within a seed all methods
see identical data. Prefix length 512, decode length 64, two KV heads,
six query heads, width 32, observation window 16, recent window 64.
K/V are independent standard normal draws rounded to the stated dtype.
Queries are FP32 standard normal in the iid task. In copy, each decode
query copies a random prefix key from positions 0–447 of its KV group.
This measures attention reconstruction, not answer accuracy. The target
is causal full softmax over the same rounded K/V including the current token,
computed in FP64. Average squared error over steps, heads and coordinates
is computed separately for each seed. The target has unrestricted memory.

Each capped method uses 16, 40 or 64 KiB of persistent array storage per KV
head. SafeSDA spends 4 KiB on FP32 state. The remainder holds 48/144/240
FP32 or 96/288/480 FP16 records. Pure KV and sliding use 64/160/256 or
128/320/512 records respectively. Temporary copies, solves and input arrays
are excluded. No peak RAM, GPU, latency or language model measurements.

- adaptive and fixed use the same archive and delta recurrence.
- adaptive_beta0 keeps the matrix allocated and zero, retaining ridge and gate.
- matched_base is the uncorrected archive read from the adaptive cache.
  It isolates correction at equal record count and leaves matrix bytes unused
  for prediction.
- kv spends the full budget on importance-selected KV. kv_x09 scales this
  output by 0.9 as a shrinkage control. sliding uses the most recent records.
- Wins count strictly lower adaptive MSE within a paired seed.

Adaptive beat fixed on mean MSE only for FP16 copy at 64 KiB
(0.00355308 vs 0.00362412, 8/10 seeds). It improved on matched_base
in all 12 means but did not beat full-budget importance KV in any mean.
At FP16 40 KiB copy, adaptive scored 0.04098624 vs 0.04129558 with
beta zero, 0.03897076 fixed, 0.03481789 KV and 0.03116591 scaled KV.
These synthetic results favor keeping adaptive opt-in. They do not
establish downstream improvements or statistical significance.
