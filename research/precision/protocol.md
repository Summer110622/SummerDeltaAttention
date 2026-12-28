# Precision and capacity protocol

Use synthetic Gaussian keys and values from research/experiment.py. Compare
P (discard routing, plus optional transient ridge) against K (archive and optional
transient ridge) at identical persistent array caps. FP32, INT8 and packed INT4
apply to keys, values and every stored state column including between updates.
Test 32 and first-16 normalized key coordinates, 16 unprojected value coordinates.
Renormalize decoded integer keys. FP32 uses the stored unit key directly. The state has the same key dimension as the archive.
A common inside-out shuffle per stream yields nested uniform samples. No stored IDs.
P reserves state even at saturation. Both fill all complete slots up to N.
No full precision residual, label or associative index persists. All streams
are written before querying. Single-thread BLAS. Accumulation in FP32 for
recurrence and prediction, FP64 for input, query and decoded archive norms, ambiguous ties, diagnostic statistics,
signal estimation and loss. The online delta update normalizes decoded keys in FP32. Inputs use
finite unmasked real values bounded by 1e10. After every nonzero update,
measure decoded squared column norms in FP64 and limit their increase to
beta times the squared decoded target component divided by (2-beta).
Shrink the integer scale or FP32 vector when necessary and verify the result. An update outside ±1e30 stops the run
before conversion, reserving headroom for reading. No integer arithmetic
speed claim.

N = 128, 512, 2048. Caps in bytes = max(3072,16N), 32N, 64N, 128N, 192N+4096.
Equal weights for alpha 0 and 0.8, sigma 0, 0.4 and 1.0. Also report sigma 1.5
as stress only. Each seed generates 128 matched queries at each noise level.
For each method, precision, length, cap and key dimension independently,
compare an initial hard 0.75 gate, a gate-only refit, then a joint search
over rates, penalties, gate and softmax-32 as specified in run.py. The
rate used initially is d/(d+N-B) for P with discards. Negative penalties
select ridge only if the retained signal estimate reaches 0.4 at d=32 or
0.4 times (Gamma(8.5) Gamma(16)/(Gamma(8) Gamma(16.5)))^2 at d=16.
This accounts for spherical projection, not integer distortion. Pool both
signal levels during training. Rank 32D vs 16D for each method and precision
by final development MSE. Break exact ties in favor of 32D. The final
portfolio across precisions uses development loss too. Report unselected
fixed-dimension results separately. The test labels never select policies.

Dev 2100000..2100015. Two matched replications A 2200000..2200031 and
B 2300000..2300031. Lock code, protocol and settings locally before testing.
Primary paired differences K minus P for both methods' selected dimensions,
per length, cap and precision, pooled over signal and primary noise within each
of 64 seeds. Two-sided paired t tests with Holm adjustment over 45 cells,
including exact ties at p=1. Intervals are marginal 95% t intervals. Other
comparisons exploratory. Report peak tracked workspace and read timing separately.


## Follow-up after the review of 146787d

The original A and B streams are replays. Evaluate the old selected layouts
and parameters with the revised numerical rules, separately from retuning.
For independent validation of the retuned rules use 64 additional seeds
3200000..3200063 across the same 45 cells. Correct these 45 tests separately.
For 512 writes also fit each family on 3, 4, 6, 10, 12, 14, 15, 17 KiB using
the same development grid, including format selection. Repeat on the prior
audit streams 3120000..3120031 and 3160000..3160063, then verify on the
64 new seeds above. Use a separate eight-test Holm family per repetition.
Signal and noise breakdowns are descriptive. Do not tune on any test stream.
Record the full raw files, the policy identifiers and their checksums.
