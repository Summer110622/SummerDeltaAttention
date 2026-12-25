# SDA+ exact and compact identity modes (F1–F6 follow-up)

Revision under review: PR #13, first head c4d7e47. No change to the original exact mode's overwrite contract. Compact mode is explicitly opt-in; it does not claim identical correctness.

## Design
- `exact_identity=True` (default): original normalized keys, stable continuous cosine deficit check.
- `exact_identity=False`: 8-byte BLAKE2b fingerprint of input direction normalized in FP64 and rounded to six decimals; require equal quantized codes on fingerprint match. A vectorized uint64 array scan avoids an unaccounted Python dictionary. This is O(B) metadata work rather than O(1) lookup; strict is O(B*d). Exact resolution of all near keys requires the exact mode. On different fingerprints or unequal codes, entries are different. A real collision with equal codes cannot be ruled out.
- For d_key=d_value=64, float32 int4, entry payload 328→80 bytes. The old 68-byte estimate was incomplete. NumPy still stores int4 in int8 arrays, so physical int4 packing is not implemented.
- F3: injected value-encoding failure after key encoding confirms state, RNG, archive, index and counters unchanged. F4: independent scale-drift and clipping tests; three targeted mutants (including enc-before-state) all fail by assertion, not import error. F5: explicit budget migration note. F6: local tests and CI status reported separately.
- Inputs with float64 storage are supported as before; compact fingerprint uses FP64 regardless of state dtype. Compact disallows nondefault overwrite tolerance or unquantized bits=None because its semantics are different.

## Fixed logical packed budget
N=16384, d=64, sigma=.3, same two seeds (0 and 1), 128 queries per seed. Correct/total across seeds. Persistent allocation is actual NumPy arrays, not RSS. No language-model claim.

| Budget KiB | bits | Exact archived | Compact archived | Exact correct /256 | Compact correct /256 | Exact allocated KiB | Compact allocated KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
|272|4|768|2956|17|41|319.75|456.73|
|272|8|645|1700|17|24|271.68|271.95|
|2064|4|6255|16384|97|256|2454.68|3555.91|
|2064|8|5249|13965|96|219|2063.89|2063.88|

In every tested row, correct predictions equal the number of queries whose target was retained, and zero evicted-target queries were correct. For the 2064 KiB int4 compact row all 16,384 entries fit in 1,392 KiB occupied logical payload, but capacity preallocation (24,490 slots) allocates 3,555.91 KiB actual arrays. No fair actual-RAM superiority follows from that row.

## Equal allocated-array budget (int4)
We derive capacity using the int8-size code arrays actually allocated by the implementation, keeping the int4 arithmetic. All eight seed/mode/budget runs verify persistent allocated-array bytes <= budget. Same task and seeds as above.

| Budget KiB | Exact arch. | Compact arch. | Exact correct /256 | Compact correct /256 | Exact allocated KiB | Compact allocated KiB |
|---:|---:|---:|---:|---:|---:|---:|
|272|645|1700|17|24|271.68|271.95|
|2064|5249|13965|96|219|2063.89|2063.88|

These counts also track retained targets (all retained correct; 0 evicted correct). Actual process RSS, temporary arrays and Python overhead are not measured.

## Fixed-capacity CPU timing
16,384 writes, float32 state/input data generated as float64, int4, three seeds 0/1/2, alternating mode order, one OpenBLAS thread. Median seconds (write loop only; no reads/index builds).

| Capacity | Exact | Compact | Exact/compact |
|---:|---:|---:|---:|
|768|1.216|1.326|0.92× (compact slower)|
|6255|2.328|1.592|1.46×|

Not a universal speed claim or a repeat of the old version's timing.

## Rewrite/collision diagnostics
Initial exploratory fingerprint from FP32-normalized state keys missed 139/600 scaled rewrites (each int4/int8, seed 11). Rather than change the chosen rounding resolution, final fingerprint normalizes the original input in FP64 to isolate storage rounding. Fresh seed 97, 600 scaled rewrites and 100 distinct neighboring pairs per input/state/bit configuration:
- Float64 inputs: compact and exact 0/600 missed rewrites for each tested state dtype and bit width.
- Float32 inputs: compact **86/600** missed rewrites, and wrong latest reads in the same 86 cases, for each state dtype and bit width. Exact 0/600. The rounding boundary problem is neither hypothetical nor necessarily rare.
- 0/100 observed false merges on distinct nearby pairs in every tested configuration; not a guarantee of no collisions. Explicit adversarial rounding-boundary test shows that compact misses an exact-mode overwrite. Forced identical fingerprint for different codes is guarded. Hence exact remains default.

## Reproduction and results
Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu; 73/73 tests passed (previous 64 + 9), no skips; quickstart passed. Optional PyTorch absent skips eight tests. Three focused mutations detected.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/compact_identity_mutations.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/compact_identity_benchmark.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/compact_allocated_benchmark.py
python -m examples.quickstart
```

Raw JSON includes each seed, count, budget, allocated bytes, and wall time. Initial exploratory results are preserved separately (old fingerprint computed after state-dtype normalization; input generated in float64). No model weights, no external datasets, and no public release claim.
