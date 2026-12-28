# Causal adaptation under changing query noise

From `research/sda_v3`, install the dependencies in `requirements.txt` and run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python switching_study.py fit test
python periods.py
```

The command replaces the files in this directory. The `test` argument alone uses the stored `selected.json` and checks that it agrees with the runtime. For online use, call `mem.read(query, mode="switching")` after sealing a `DiscardMemory`. Call `mem.reset_history()` when starting a new stream. The existing `adaptive` and new `switching` readers maintain separate histories.

## Filter

The state is a probability distribution over a reset rate and the current noise level. The three rates and the four levels each start equally probable. The marginal level probabilities supply the prior **before** reading the current query. To predict the next level, multiply the joint distribution by the current level evidence, normalize over all entries, and then, for each rate h, replace fraction h of that row's mass with a uniform draw over the four levels. A draw can repeat the same level. For h = 1 the noise level is independent between queries. The filter never sees labels, the schedule, or the time of a switch. The likelihood approximation and fallback scale bank are shared by all three policies.

The selected rates are 0.002, 0.03 and 1. The filter holds 12 FP64 log probabilities and three FP64 rate constants (96 and 24 bytes). Log weights prevent an unlikely rate from being permanently rounded to zero. Batch prediction normalizes within each level before multiplying by stored values. The existing adaptive mode can store 32 four-component FP64 vectors (1,024 bytes). Both modes use the shared likelihood tables. The runtime can hold both histories. These costs are outside the key, value and state payload.

## Experimental design

This experiment changes the read rule of the FP64 half-retention hybrid P. It holds the write policy, archive, state, lookup tables and scale calibration fixed. It is separate from the precision and byte-budget studies.

- Development streams use seeds 1800000–1800015. For each of 12 candidate rate sets, average the MSE equally over 128 queries, the eight schedules, six length–signal cases and 16 seeds. `development.csv` holds individual seed and case scores. `grid.csv` gives the averages.
- Evaluation uses fresh seeds 1810000–1810031 with the winning rates fixed. Each seed has lengths 128, 512, 2048 crossed with linear signal fractions 0 and 0.8. Queries refer to previous writes. The three methods share target positions and Gaussian noise directions.
- Four schedules keep the standard deviation fixed at 0, 0.4, 1 or 1.5. The iid schedule samples one of these levels uniformly for each query. The alternating schedule uses four 32-query blocks at 0, 1.5, 0 and 1.5. The two half-stream schedules switch once after 64 queries, in either order.
- `raw.csv` contains per-seed, per-case mean squared errors per value coordinate. In the first4 window, average the first four queries immediately following each scheduled change. There are 12 such queries per alternating stream and four per half-stream switch. The start of the stream is excluded from this window.
- `summary.csv` averages the six cases within each seed, then averages across seeds. Differences subtract each comparator from switching, so a negative difference favors switching. Each 95% interval is a paired Student interval with 31 degrees of freedom. These are exploratory pointwise comparisons without multiplicity adjustment. The extra switch windows overlap the whole-stream summaries.
- The batch evaluation is checked against 3,072 streaming predictions across all eight schedules and all three readers on the first evaluation seed at length 128, signal fraction 0. Labels are used only for fitting on development data and scoring. The level products are approximations when missing targets recur.

## Observed trade-off

On the 32 held-out seeds, switching lowered average MSE relative to the previous adaptive rule on all three block schedules. For alternating blocks, switching scored 0.47360 versus 0.53166 for adaptive and 0.48925 for uniform. Immediately after changes, switching still lagged the uniform prior (0.63155 versus 0.55682 over the first four queries). Under independent level draws, switching also slightly increased MSE relative to uniform (0.42607 versus 0.42542). The new mode is optional. It preserves the existing readers for applications with different noise schedules.

## Block length sensitivity

The second command replays the 32 audit seeds 3110000–3110031 at 128 writes, both signal fractions and eight ordered pairs of levels. Each pair alternates every 1, 2, 4, 8, 16, 32 or 64 queries. No rates are refit. See [per-seed results](periods_raw.csv.gz) and [paired comparisons](periods.csv). After averaging the two signal fractions per seed and applying Holm correction over 56 schedules, switching beats the uniform prior in 21, loses in 10 and has no significant difference in 25. The intervals in the table are pointwise.
