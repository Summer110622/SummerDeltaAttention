# Summer Delta Attention (SDA)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23613123.svg)](https://doi.org/10.5281/zenodo.23613123)

**Author: summer** · MIT License · research reference / unreviewed manuscript

Summer Delta Attention v5-Gated (SDA-5) combines a **no-decay delta-rule fast-weight state** with a **bounded archive of original key/value pairs** and a **confidence-gated residual correction**. This repository is an educational research prototype, not a pretrained LLM or optimized linear-attention kernel.

## Version 3 manuscript

[Paper](papers/v3/SDA-v3-EN.pdf) · [LaTeX](papers/v3/SDA-v3-EN.tex) · [Experiments, data and Japanese guide](research/sda_v3/README.md)

The V3 study routes only rejected and evicted records to the delta state. The revised hybrid reduced average reconstruction MSE versus a larger, regression-assisted archive under the same persistent array budget in six synthetic settings with FP64 storage and 32-dimensional keys. The advantage reversed under sustained strong noise. The [research implementation](research/sda_v3/sda_v3.py) is separate from the package API described below.

The [precision study](research/precision/README.md) varies the archive and recurrent state together across FP32, INT8 and packed INT4. At fixed precision, the hybrid wins 14 of 45 comparisons and the archive wins eight after Holm correction. All 22 effects replicate on 64 new seeds, which add one archive win. With each method free to select its format, the archive has lower mean MSE in five of the original 15 settings, the hybrid in one (inconclusive), and nine tie. In [additional trials](research/precision/replications/summary.csv) at 512 writes the hybrid wins at 3, 4 and 6 KiB, and the archive wins at 12 KiB. The ceilings cover persistent arrays only. The [switching study](research/sda_v3/switching_results/README.md) tests changes in query noise for the FP64 reference.

### Recall at the same storage ceiling

The [adaptive study](research/adaptive/README.md) tests a recent window (W), a choice of whether and when to allocate a delta matrix (D), and a fitted mixture of predictions (N). After 512 writes, half the queries sample all positions uniformly and half sample the last 64. We selected policies on 16 development seeds and froze them for two disjoint trials of 64 paired seeds each. The baseline B and WDN now share the same softmax scale choices (24, 32, 40 and 64).

At **8 KiB**, each WDN buffer uses exactly 8,192 bytes. The table reports mean squared error per value coordinate over all 128 test seeds. Lower is better. KV uses a separately tuned window and fitted readout with no delta matrix.

| Format | Pairs in WDN | Baseline B | WDN | Reduction vs B | KV |
|---|---:|---:|---:|---:|---:|
| FP32 | 32 | 0.60187 | 0.48213 | 19.9% | 0.48675 |
| INT8 | 136 | 0.47347 | 0.26401 | 44.2% | 0.27165 |
| INT4 | 246 | 0.36713 | 0.20183 | 45.0% | 0.20226 |

- **Storage precision.** [Direct paired comparisons](research/adaptive/revision/results/precision.csv) favor INT4 at the six tested ceilings from 3 to 16 KiB and INT8 at 32 KiB. At 96 KiB all three retain all 512 pairs. FP32 and INT8 outperform INT4, and the difference between FP32 and INT8 is inconclusive. Capacity and policy selection both affect this comparison.
- **Contribution of the matrix.** WDN improves on B in 22 of 24 cells in each trial and in the pooled analysis. The two inconclusive cells are INT8 at 32 and 96 KiB. Against KV, WDN improves in 13 pooled cells, including only INT8 at 8 KiB. Changing allocation timing alone gives no significant gain in the 17 cells that actually switch. Each comparison uses Holm correction across 24 tests. All 22 pooled improvements over B also survive correction across the 216 mixed-recall contrasts.
- **Early records.** With the mixed policies held fixed, WDN increases error on the first 64 writes in 18 pooled cells. Retuning for uniform queries alone gives five improvements over B and 19 inconclusive results.

The ceiling covers the per-stream data buffer, including quantization scales. Shared parameters (224 bytes of mixture weights per fitted policy), counters, random generator state and workspace are separate. These CPU experiments measure synthetic recall after the last write. They do not measure language-model quality, latency or peak RAM/VRAM.

[Reproduction and data](research/adaptive/revision/README.md) · [Paired results](research/adaptive/revision/results/paired.csv) · [Japanese report](research/adaptive/SDA-Adaptive-results.pdf) · [Earlier audit](research/adaptive/audit/README.md)

## Experimental SafeSDA decode cache

The opt-in `SafeSDA` NumPy reference retains important prefix K/V according to
causal attention mass, protects a rolling recent window, and restricts the
delta-assisted ridge correction to 10% of the exact-archive output norm.
Both backends bypass correction until the first discard and commit each step
only after a successful read. Set `gate="adaptive"` for a per-query-head gate.
The fixed gate remains the default after [paired synthetic tests](research/safe_gate/README.md).
An optional device-resident PyTorch implementation supports FP16, BF16 and FP32 KV.
Both support grouped-query attention, explicit per-KV-head byte ceilings,
and matched no-delta and equal-budget pure-KV controls. It does not change the
existing SDA APIs or published benchmarks. The correction bound is not a
guarantee of generation quality; delta-specific gains in real LLMs remain
unproven.

[API, equations, scope and example](docs/benchmarks/safe-sda.md)

## Algorithm

For normalized keys `k` and queries `q`, with `F` of shape `(d_key, d_value)`:

```text
error = v - F.T @ k
F     = F + beta * outer(k, error)              # no multiplicative decay
j     = argmax_i cosine(q, archived_key[i])     # exact archive scan
accept = cosine(q, archived_key[j]) >= tau
out    = F.T @ q + accept * (archived_value[j] - F.T @ archived_key[j])
```

The bounded archive samples write positions with Algorithm R when there are no retained-key rewrites. A retained-key rewrite overwrites its slot and advances the write counter without a random draw, so mixed streams are not uniformly sampled over unique keys. **It is not a constant-memory exact-recall solution:** it incurs `O(B(d_key+d_value))` archive memory and `O(B*d_key)` query-search work, in addition to the `O(d_key*d_value)` delta-state update. Exact retrieval of an archived key algebraically recovers its saved value, but this does not generalize to unseen or missing keys.

## Quick start

```bash
python -m pip install -e ".[research]"   # research extra: pandas + matplotlib + scipy (library alone needs only NumPy)
python -m examples.quickstart
python -m unittest discover -s tests -v
```

Python >=3.10 and NumPy >=1.24 are required. The [reference module](summer_delta_attention/reference.py) exposes `SummerDeltaAttention`, `kda_proxy_state` and `full_kv_attention`.

## Batched reads / 読み取りのバッチ化

For many independent queries against the same state, replace the Python loop
with `SummerDeltaAttention.read_batch`:

```python
# queries: (n_queries, key_dim); write the stream before calling this.
outputs = sda.read_batch(queries, batch_size=256, archive_block_size=4096)
outputs, info = sda.read_batch(queries, details=True)
# outputs and info["fast"]: (n_queries, value_dim)
# info["similarity"] and info["accepted"]: (n_queries,)
```

This path normalizes queries in batches and uses matrix products for archive
search and state readout. It scans the full archive in tiles, with a score
workspace bounded by `batch_size * archive_block_size` elements (4 MiB at the
defaults in float32). Input/output arrays, diagnostics and other temporaries
are additional. The recurrence, reservoir, overwrite rules and correction
equation are unchanged. Near-ties and gate-boundary decisions use the original
scalar read path; other outputs may differ by floating-point roundoff.

On one Ryzen 5 3600 CPU with one OpenBLAS thread, a 256-query float32 benchmark
observed **12.35×** speedup at 512 archived pairs and **5.57×** at 4,096 pairs.
These are medians of per-seed speedups over three seeds, not universal latency
guarantees. Setup/writes are excluded. See [conditions and seed-level evidence](docs/benchmarks/batched-reads.md).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m research.benchmark_reads
python -m unittest discover -s tests -v
```

Use `read()` for single-query/online write-read workloads. Batching across
intervening writes would change the meaning of those reads. The API is for
`SummerDeltaAttention`; `SummerDeltaAttentionPlus` does not expose it.
No new library dependencies are required. Tie-heavy inputs and thresholds near
typical similarities can reduce the benefit by triggering scalar fallbacks.

For rejection-heavy workloads, opt in to confidence pruning:

```python
outputs = sda.read_batch(queries, prune_rejected=True)
```

This skips runner-up checks for wholly rejected score tiles while still scanning
every archived key. Accepted matches and gate-boundary decisions retain their
numerical guards. The default is `False`: hit-heavy workloads can be slower.
See the [paired benchmark and limitations](docs/benchmarks/confidence-pruning.md).

## Experimental trainable SDA-SoftChunk

An optional PyTorch research prototype is available as `summer_delta_attention.softchunk`:

```bash
python -m pip install -e '.[trainable]'
```

`delta_state_chunked` computes the same no-decay delta recurrence with chunkwise
unit-triangular solves; `SoftChunkMixer` adds a bounded, Algorithm-R KV reservoir,
a learned temperature, and a learned soft confidence gate. Discrete reservoir
selection and any supplied padding/validity masks do not receive surrogate
gradients. The API is an experimental, noncausal read-after-write encoder
primitive, not a pretrained model or production kernel. Unlike the inference archive, SoftChunk samples distinct positions and does not overwrite duplicate projected keys; retained duplicates may mix during softmax:

```python
from summer_delta_attention.softchunk import SoftChunkMixer

mix = SoftChunkMixer(width=128, capacity=64, chunk_size=64)
output = mix(hidden_states, valid_mask=valid_tokens)  # (batch, time, width)
```

The recurrence/state equation, soft archive correction, gradients, padding
behavior, and research-only benchmark limitations are documented in
[`docs/benchmarks/softchunk-real-data-pilot.md`](docs/benchmarks/softchunk-real-data-pilot.md).
Install the optional extra before running its tests; they skip cleanly when
PyTorch is not installed:

```bash
python -m unittest tests.test_softchunk -v
```

同じ状態に対する複数クエリをまとめて処理するAPIです。検索の近似化は行わず、
クエリ側・アーカイブ側の両方を分割して一時メモリを制限します。
速度の数値は特定CPU・合成入力での測定で、書き込み時間は含みません。

## Experiment figures

The following PNG plots are included in this repository under [`assets/readme/`](assets/readme/). They are derived from the **16-seed synthetic benchmark**, not language-model training. Reproduce the figures using `research/summary_results.csv` and `research/figures.py`.

### Main comparison: SDA vs KDA

<p align="center">
  <img src="assets/readme/fig_main_comparison.png" alt="Main comparison chart between SDA and KDA across methods and memory settings" width="900" />
</p>

**Figure 1.** In the synthetic exact-key recall benchmark, calibrated SDA-5 with a 50% archive reaches **0.4721 ± 0.0099** MSE, compared with **0.9336 ± 0.0098** for the KDA-style recurrent proxy. The README figure highlights the central caveat: SDA improves recall here by using a substantially larger external archive.

### Memory / accuracy Pareto view

<p align="center">
  <img src="assets/readme/fig_budget_pareto.png" alt="Pareto chart showing memory-accuracy tradeoff for SDA, KDA and baselines" width="980" />
</p>

**Figure 2.** This plot visualizes the trade-off between value-reconstruction error and total state-plus-storage footprint. KDA and no-decay DeltaNet remain compact (**4 KiB**) but have higher reconstruction error, whereas SDA lowers error by spending additional archive memory.

### Noise and sequence-length scaling

<p align="center">
  <img src="assets/readme/fig_noise_scaling.png" alt="Noise and sequence-length scaling figure for SDA, KDA and baselines" width="980" />
</p>

**Figure 3.** The third figure summarizes sensitivity to query noise and scaling with sequence length under the study protocol in `research/experiment.py`. These are controlled synthetic experiments, not downstream language-model evaluations.

## Manuscripts / 論文

- [English academic paper (PDF)](papers/Summer_Delta_Attention_vs_KDA_EN.pdf) · [English Markdown](papers/SDA_vs_KDA_EN.md)
- [日本語論文 (PDF)](papers/Summer_Delta_Attention_vs_KDA_JA.pdf) · [日本語Markdown](papers/SDA_vs_KDA_JA.md)
- [Prior numerical study and reproduction script](research/experiment.py) (NumPy and pandas; its reported results use **16 held-out random seeds**, separate development calibration, and an untrained channel-gated KDA recurrence **proxy**)

- [How it works / 仕組み (docs/wiki)](docs/wiki/Home.md) — bilingual explanation of the mechanism

The included 5-page bilingual PDF papers contain the academic figures and full study; the Markdown versions give GitHub-readable equations, protocol, key measurements, and citations.

## Synthetic recall results (not a language-model benchmark)

| Method | Value MSE (n=512, exact-key queries) | State + stored KV (KiB) |
| --- | ---: | ---: |
| SDA-5 calibrated, 50% original KV archived | **0.4721 ± 0.0099** | 100 |
| Indexed KV, zero fallback, same archive | 0.4962 ± 0.0101 | 96 |
| KDA-style channel-decay proxy (untrained) | 0.9336 ± 0.0098 | **4** |
| No-decay DeltaNet, calibrated | 0.9301 ± 0.0098 | **4** |
| Zero predictor (always outputs 0) | 0.9786 ± 0.0098 | 0 |
| Softmax over the same retained KV (no gate, no fast state) | 0.7432 ± 0.0155 | 96 |

These values come from the **separate benchmark** in `research/experiment.py`, not from `examples/quickstart.py`. KDA uses a deterministic development-calibrated gate, **not** a trained Kimi Linear implementation. SDA uses 25× the nominal state+KV capacity of the proxy. The sharp full-KV softmax comparator is not an equal-memory or trained full Transformer. The observed result **does not prove SDA is superior to KDA** or that the full hybrid is linear-time.

## Reproduce prior synthetic study

```bash
python -m pip install numpy pandas matplotlib
OPENBLAS_NUM_THREADS=1 python research/experiment.py
OPENBLAS_NUM_THREADS=1 python research/figures.py
```

The script writes `configuration.json`, `raw_results.csv`, `summary_results.csv` and `paired_results.csv` (per-seed paired differences with 95% Student-t intervals) next to itself; all four are committed so the numbers can be audited. `tests/test_artifacts.py` fails if the committed CSV, `figures.py` and the README headline numbers drift apart, and `tests/test_reference.py` checks that the packaged class agrees with the benchmark's SDA implementation.

## SDA+ (experimental, opt-in)

`SummerDeltaAttentionPlus` (`summer_delta_attention/plus.py`) is an additive variant; `SummerDeltaAttention` is unchanged. It keeps the same delta state and reservoir archive and adds four switchable pieces: an int8/int4 quantized archive (more retained KV per byte), a k-means clustered read (scan only `probe` clusters), a soft sigmoid confidence gate, and a top-m softmax correction.

```python
from summer_delta_attention import SummerDeltaAttentionPlus as Plus
cap = Plus.capacity_for_budget(272 * 1024, 64, 64, bits=4, dtype="float32")
sda_plus = Plus(64, 64, capacity=cap, bits=4, dtype="float32")
```

Equal **logical payload** synthetic recall, top-1 retrieval of the written value from a noisy key (N=16384, query noise σ=0.3, 2 seeds × 128 queries; `OPENBLAS_NUM_THREADS=1 python research/plus_equal_memory.py`). Re-measured after the overwrite/scale audit:

| Byte budget | SDA original (float32) | SDA+ int8 | SDA+ int4 | SDA+ int4, no state, no gate |
|---|---:|---:|---:|---:|
| 272 KiB | 0.043 | 0.066 | 0.066 | 0.031 |
| 2064 KiB | 0.223 | 0.375 | 0.379 | 0.430 |

How to read this (please do not over-claim):

- **The capacity gain is smaller after correct accounting.** At 272 KiB the retained counts are 512 / 645 / 768 (original / int8 / int4); at 2064 KiB they are 4096 / 5249 / 6255. The previous benchmark omitted original-key overwrite metadata and used FP16 scales; its numbers are historical and not comparable at the same stated budget. The current results do not demonstrate an advantage from the state, gate or top-m.
- Quantized archive identity uses original normalized keys and a stable cosine-deficit comparison, not compressed-code equality. Original keys are included in the payload, along with scales (FP32 for FP32, FP64 for FP64) and the index's actual array bytes. The logical budget assumes packed int4 codes and counts only occupied slots; the NumPy implementation stores int4 in int8 arrays and preallocates all slots. Use `allocated_array_bytes` for persistent array allocation, not peak RSS. No process memory or latency claim is made.
- Quantized read similarity is cosine similarity of the decoded direction, bounded to [-1,1]. Very high thresholds can still reject original-key queries because quantization changes direction; normalization does not undo that distortion.
- Synthetic i.i.d.-style recall only (64 topic clusters, no recency, overwrites or distractors); not a language-model benchmark. No trained KDA/Kimi Linear is involved.
- Reads rebuild the k-means index lazily after writes, so write-heavy interleaved workloads pay that cost; no latency claim is made.

### Optional compact identity (unreleased)

```python
cap = Plus.capacity_for_budget(272 * 1024, 64, 64, bits=4,
                               dtype="float32", exact_identity=False)
sda_compact = Plus(64, 64, capacity=cap, bits=4, dtype="float32",
                   exact_identity=False)
```

The default `exact_identity=True` preserves continuous, full-precision
overwrite matching. `exact_identity=False` is an explicit **approximate**
option for quantized archives: an eight-byte BLAKE2b fingerprint of the original
direction (FP64 normalization, six-decimal component rounding), with a matching
quantized-code guard. It uses a vectorized scan of uint64 fingerprints rather
than an unaccounted Python dictionary. Identical signed-zero/literal rewrites
are covered by tests; rounding and quantization boundaries may miss scaled or
near-identical rewrites, and fingerprint collisions are not impossible. It does
not implement the continuous `overwrite_tol` contract; non-default tolerances
and `bits=None` are rejected in compact mode.

**Budget migration notice:** for d_key=d_value=64, float32 int4, the historical
68-byte estimate was incomplete. The corrected exact payload is 328 bytes per
entry; compact is 80 bytes (excluding state/index). Existing capacity values
remain valid, but recompute a budget-derived capacity with the chosen mode.
For int4, N=16,384, sigma=.3, seeds 0/1 × 128 queries (synthetic):

| Budget basis | KiB | Exact retained entries | Compact retained entries | Exact top-1 | Compact top-1 |
|---|---:|---:|---:|---:|---:|
| logical packed payload | 272 | 768 | 2956 | 17/256 | 41/256 |
| logical packed payload | 2064 | 6255 | 16384 | 97/256 | 256/256 |
| allocated persistent arrays | 272 | 645 | 1700 | 17/256 | 24/256 |
| allocated persistent arrays | 2064 | 5249 | 13965 | 96/256 | 219/256 |

All correct queries had retained targets. At fixed capacity 6255, 16,384
writes took median 2.328s exact vs 1.592s compact (three CPU runs); at capacity
768 compact was slightly slower. Fresh scale-rewrite tests with float32 inputs
found 86/600 compact misses versus 0/600 exact; float64 inputs had 0/600 misses
in both. This is why exact remains the default.

The NumPy reference still stores int4 codes as int8, so compare measured
`allocated_array_bytes` as well as logical packed payload. This property
excludes temporary workspaces and Python/allocator overhead, not a peak-RSS
measurement. See the [compact-mode report](research/audit_20261225_results/COMPACT.md)
and reproducible benchmark `research/compact_identity_benchmark.py`.

### Independent adversarial numerical follow-up (unreleased)

The independent check of the compact-mode head identified five additional
counterexamples: opposite maximum finite writes, extended-precision fingerprint
collapse, FP16 empty/zero-norm clusters, high-dimensional FP16 key normalization,
and budgets smaller than the mandatory state. These are repaired in the
follow-up with regression tests.

- Delta writes are staged and retry with per-column scaling if the ordinary
  expression overflows. An unrepresentable update raises before modifying
  state, archive or reservoir counters. Exceptional read results are scaled
  or rejected explicitly; a fully accepted archive answer does not multiply
  a non-finite fast projection by zero. The raw `fast` diagnostic can still be
  non-finite when that unused projection itself is unrepresentable.
- Inputs are validated before allocation/use; FP16 normalization and index
  accumulation promote precision. Empty/zero-direction cluster sums retain
  their previous finite centroid; unsuccessful index builds remain dirty.
- Compact fingerprints preserve extended input precision until normalization;
  the original approximation contract and measured float32 rounding misses
  still apply. Impossible logical budgets raise rather than return a capacity
  whose fixed state exceeds the budget.

The compact-mode speed figures above were measured on the preceding head, not
a speed promise for these extra finite-state checks. See
[the independent audit follow-up](research/audit_20261225_results/ADVERSARIAL.md)
for the rechecked retrieval numbers and reproducible tests.

## How to read the results (added after adversarial review)

- **The headline gap is mostly archive size.** Indexed-KV error is about `1 − hit rate`. The fast delta state improves misses by only ~5% and is barely better than the zero predictor (0.930 vs 0.979 MSE). Paired difference of SDA over indexed KV: **+0.0241 [0.0217, 0.0265]** at n=512, but **+0.0019 [−0.0011, 0.0050]** at n=2048 (indistinguishable from zero).
- **Hard gate vs soft attention.** With the full archive (ρ=1; 196 KiB for SDA vs 192 KiB for full KV) and query noise σ=1, SDA reaches 0.665 MSE (n=512) while plain softmax attention reaches 0.0415; the gate accepts only 29.6% of queries although the correct key is retrieved 97.5% of the time. The threshold was calibrated on σ∈{0, 0.4} at 50% retention only. On a *partial* archive (ρ=0.5, σ=0) softmax over the retained KV is much worse (0.743) than gated retrieval.
- **Task bias.** Queries are uniform over all past keys with i.i.d. random keys/values: no recency, overwrites, distractors or anisotropic keys. Calibration of the "KDA proxy" therefore selects almost no forgetting, and the proxy (time-invariant per-channel decay) is not Kimi Delta Attention.
- **Capacity.** d_k=32 holds ~32 associations but 512–2048 are written; no equal-memory baseline with a larger state or a recency/eviction-policy KV cache is included.

## Audit follow-up (unreleased)

- Stable original-key matching fixes float32 re-scaled rewrites and SDA+ signed-zero/re-scaled duplicates, without merging distinguishable nearby keys at the default cosine-deficit tolerance.
- SDA+ scales use at least FP32, quantization is checked before state/stream mutation, and archived decoded directions are normalized. Clustering clamps the requested number of clusters to the number of entries and rebuilds with a separate reproducible seed.
- The index reports actual array bytes and logical archive accounting includes overwrite identity. The new budget numbers above replace the prior incomplete accounting.
- SoftChunk retains position-based semantics, accepts NumPy integer chunk sizes, and validates gate/index/mask shapes even when the archive is empty.

## Errata / changes in 0.1.1

- Fixed: rewriting an archived key now **overwrites** its slot. Previously the oldest value for a duplicate key was returned and the correction cancelled the freshly updated delta state. (Behaviour change: duplicates no longer consume archive capacity.)
- Fixed: normalisation no longer overflows for huge finite vectors; the archive is a preallocated array (no per-read `np.stack`); `kda_proxy_state` validates that keys are L2-normalised.
- Fixed: `research/summary_results.csv` was stale (method names differed from `experiment.py`, KDA identical to DeltaNet, so `figures.py` could not run and the README's 0.9336 was absent). It is regenerated; the README/manuscript numbers reproduce, including the paired intervals. `raw_results.csv`, `configuration.json` and the new `paired_results.csv` are now committed.
- Added: zero-predictor and same-archive softmax baselines; reservoir-uniformity, overwrite, gate, dtype and overflow tests; library-vs-benchmark equivalence test.
- Not changed: the PDF/Markdown manuscripts (their reported numbers were re-checked against the regenerated CSV, but they do not include the two new baselines), and the open limitations above.

See [study protocol](papers/SDA_vs_KDA_EN.md) for the dev/test split, confidence gate, fairness limitations and references. Reports and implementations are experimental and should be cited as unreviewed work.
