# Independent adversarial audit follow-up

Audited head: `c9cb99a3e2162b0cd5b25fd7a7a5dbafedf85aec` (PR #13).
An independent assistant instance using the current available model (not Astra 6.3) inspected the pinned sources and raw benchmark blobs, and reproduced five additional counterexamples. The owner requested fixes. No changes to the exact default or approximate compact contract other than bug corrections.

| Finding | Before (audited head) | Repair |
|---|---|---|
| A1 high: opposite maximum finite writes | Both modes and FP32/FP64 produced state Inf/NaN and read NaN for beta=1, keys [1,0] and values max, -max. | Staged ordinary candidate; retry scaled per column only on overflow. If actual update cannot be represented, reject before state/archive/RNG/counter mutation. Shared reference and plus path. Stable read fallback, explicit error for unrepresentable result; fully accepted plus archive no longer multiplies invalid fast diagnostic by zero. |
| A2 medium: longdouble compact fingerprint | Legal 1e400 and 1e-400 input pairs with second components ratio .01 vs .02 collapsed to one slot in compact, exact retained two. | Preserve extended input precision during normalization then cast normalized coordinates to FP64 before fingerprint; reject invalid key atomically. |
| A3 medium: FP16 zero/empty cluster | With 64 near +/-axis keys, int2, two clusters, seed 0, empty/zero cluster normalization could create NaN. Failed rebuild marked clean. | FP32+ index accumulation, zero norms keep old centroids, dirty flag cleared only after successful build. |
| A4 medium-low: FP16 high dimensional normalization | All-ones 65536-dimensional key produced all-zero codes/inf scale/NaN output. | Promote normalization to at least FP32, validate encoded/decoded norms, scalar and batch reference paths. |
| A5 low: impossible budget | 1-byte budget with 64x64 FP32 state returned capacity zero despite mandatory 16384-byte state. | Reject nonfinite or sub-state budget explicitly. |
| Additional validation | NaN threshold/temperature or scale and fractional integer settings accepted or failed late. | Validate finite/range constraints and integer fields before use; safe large finite softmax arithmetic. |

A2 is specific to the compact fingerprint implementation; A1/A3/A4/A5 are inherited numerical/accounting edge cases. These are distinct from the documented compact boundary misses on FP32 scaled inputs. The compact approximation is not changed into an exact identity contract.

## Regression validation
CPU, Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu. 84/84 tests passed, 0 skipped on this Linux host, including 11 new tests; the extended precision case skips on platforms without wider longdouble. Existing 73 tests passed. Previous three targeted mutation checks still detected by assertions. Quickstart passed. In tests, FP32/FP64 opposite extremes recover -max, genuine overflow raises atomically, high-dimension FP16 read returns the expected value, extended-precision keys are no longer collapsed, and index failure remains retryable.

## Rechecked benchmark
Repeat the equal *allocated persistent array* int4 experiment from compact report (N=16384, sigma=.3, seeds 0 and 1, 128 each). Every non-timing field in the eight runs (capacity, archive size, logical and actual allocated array bytes, correct and retained/evicted denominators and numerators) is identical to preceding head. At 2064 KiB, exact 96/256=37.5%, compact 219/256≈85.5%. At 272 KiB, exact 17/256, compact 24/256. All retained queries correct and all evicted queries incorrect; this is retention, not broad quality. Timing is recorded in raw data, but fixed-capacity speed ratios from the preceding head are historical; no new speed comparison claim.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/compact_identity_mutations.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/compact_allocated_benchmark.py
python -m examples.quickstart
```
No change to archived papers, Lean, or training models. Raw diagnostics of an unused fast projection can be nonfinite if it is intrinsically unrepresentable (not a nonfinite returned archive value or corrupted state).
