# SafeSDA — bounded post-prefill cache (experimental)

SafeSDA is a separate opt-in reference API motivated by a generation failure
observed when replacing a pretrained model's KV readout. It is **not** the
original SDA-5 algorithm or a change to the published V3/precision experiments.
"Safe" denotes a bounded correction, not a guarantee of correct generation.

## Usage

```python
import numpy as np
from summer_delta_attention import SafeSDA

rng = np.random.default_rng(17)
# Projected, position-encoded prefix: G KV heads, H query heads, N tokens.
G, H, N, D = 2, 6, 512, 32
K = rng.normal(size=(G, N, D)).astype(np.float32)
V = rng.normal(size=(G, N, D)).astype(np.float32)
Q = rng.normal(size=(H, N, D)).astype(np.float32)
options = dict(budget_bytes=40*1024, recent_window=64, gate="adaptive")
sda = SafeSDA.from_prefix(K, V, Q, **options)
# No-matrix control, identical retained archive:
matched = SafeSDA.from_prefix(K, V, Q, **options,
                              delta_enabled=False, archive_capacity=sda.capacity)
# Equal-ceiling pure KV: spend the matrix bytes on more records.
pure = SafeSDA.from_prefix(K, V, Q, **options, delta_enabled=False)
q, k, v = Q[:, -1], K[:, -1], V[:, -1]  # illustrative new token only
output, diagnostics = sda.step(q, k, v, details=True)
print(output.shape, sda.payload_bytes_per_head)
# (H,D); diagnostics: base, correction, gate, fallback
```

### Optional PyTorch implementation (CPU / device-native)

Install the existing optional dependency with `pip install -e '.[trainable]'`.
The same interface is available as `summer_delta_attention.safe_torch.SafeSDATorch`;
give it device-resident PyTorch tensors instead of NumPy arrays:

```python
import torch
from summer_delta_attention.safe_torch import SafeSDATorch
device = "cuda" if torch.cuda.is_available() else "cpu"
tK, tV, tQ = (torch.from_numpy(x).to(device) for x in (K, V, Q))
cache = SafeSDATorch.from_prefix(tK, tV, tQ, budget_bytes=40*1024)
answer = cache.step(tQ[:, -1], tK[:, -1], tV[:, -1])
```

This version additionally supports BF16 KV storage. FP32 reads, delta and
ridge operations stay on the tensor device (CPU/CUDA autocast disabled inside
the cache). Outputs are cast back to query dtype; the trust-region diagnostic
is in FP32 before that rounding. It validates finite inputs (magnitude at
most 1e12) and restricts the ridge coefficient to [1e-12,1e12]. Python loops,
validation synchronization, FP32 solve and allocations make this a research
reference, not a fused GPU kernel. CPU parity and BF16 tests are included;
CUDA parity and performance remain unmeasured.

In a decoder, preserve the model's original Q/K/V projections and positional
encoding, call `step` with the **current** token's Q/K/V, then apply the
model's output projection. The example is single-stream, one isolated
attention layer; create independent instances per stream/layer. Supply
unpadded observed tokens only. No arbitrary masks, packed batches, training,
RoPE repositioning, cache serialization or Hugging Face model patch is
provided by either reference. Full prefill must be computed separately.
The query suffix may be supplied instead of all prefix queries, provided it
corresponds to the final observed prefix positions. GQA heads are contiguous
groups of H/G sharing a KV head.

## Algorithm

For each KV head, compute the attention mass of the last 16 observed prefix
queries (across its GQA query-head group). Use causal masking, raw scaled
dot-product attention and stable chronological tie-breaking. Reserve a
recent window of up to 64 records and one slot for the first decode token;
fill remaining slots with the highest-mass older records. Freeze the older
selection and roll the recent window during decode. Inputs are assumed to
already include any model-specific positional transform.

Unretained prefix entries, in chronological order, and subsequently evicted
recent entries update the normalized no-decay delta state:

```text
u = normalize(k)
S = S + beta * outer(u, v - u @ S)
```

The current record is appended before the read; at capacity the oldest
recent record is sent to the matrix before the read. This follows the Qwen
pilot's write/read ordering. The retained K/V are not added to S.

For a query q, use raw keys X and values Y for the exact archive attention,
and normalized keys U only for the regression:

```text
a = softmax(scale * q @ X.T) @ Y
R = solve(U.T @ U + lambda * I, U.T @ Y + lambda * S)
b = normalize(q) @ R
c = mix * (b - a)
c = c * min(1, relative_clip * norm(a) / max(norm(c), 1e-12))
out = a + gate * c
```

Before the first rejected prefix record or rolling eviction, both modes
return archive attention directly and skip the solve. After a discard,
`gate="fixed"` (default) uses multiplier 1. With `gate="adaptive"`, each
query head uses `min(1, discarded_count / retained_count) * (1 - max(p))`,
where p is that head's current archive softmax. This heuristic attenuates
the clipped correction when few records are missing or one retained key
dominates. With one retained key the adaptive multiplier is always zero.
No future queries, labels or learned parameters are used. Diagnostics report
the multiplier (zero for bypass/fallback) and the final gated correction.
See [paired comparisons](../../research/safe_gate/README.md).

Each step stages a copy of the K/V arrays and, on eviction, a new delta
state. Only a successful read including output conversion commits the arrays
and counts. Exceptions leave the prior cache available for retry. Staging
can temporarily duplicate the persistent payload and adds O(B*(Dk+Dv))
copy work per KV head. This workspace is outside the persistent budget.

Defaults are beta=0.2, lambda=32, mix=0.1 and relative_clip=0.1. The final
two parameters are restricted to [0,0.1]; the correction norm is bounded by
0.1 times the archive output norm for each query head, and is zero if the
archive output norm is zero. A failed or nonfinite ridge read falls back to
the archive output and is exposed in the optional diagnostics. This is
local to a read: it does **not** bound final logits, guarantee stable
generation, or guarantee that delta outperforms an equally sized exact KV
cache.

## Storage and complexity

For one KV head with capacity B, key width Dk and value width Dv, storage
element size s bytes (FP16 or FP32), the allocated persistent array payload is
`B*(Dk+Dv)*s + 4*Dk*Dv` bytes with delta, and just the first term without it.
The constructor derives B from the per-head byte ceiling; an explicit smaller
B allows matched archive controls. No extra persistent per-record indices
are needed since keys are already position-encoded and the older archive is
fixed. Both implementations store FP32 state. NumPy uses FP64 compute for
numerical robustness and returns FP64 outputs; cast at the integration
boundary. It does not claim BF16 storage (FP16 and FP32 are supported).

The prefix scoring takes O(H*w*N*Dk) work with a temporary score array
of O(H*w*N), where w is the observation window. The delta update takes
O(Dk*Dv); the archive read takes O(B*(Dk+Dv)) per query head.
The uncached ridge solve also costs O(B*Dk*(Dk+Dv)+Dk^3+Dk^2*Dv)
per KV head. With fixed B and widths, this decode work is independent of
past sequence length, but is not necessarily faster than full attention.
Full prefill, source arrays, input/output, working arrays, allocation
overhead and model weights are outside the memory ceiling. The reference
does not measure total RAM/VRAM or latency.

## Evaluation protocol

The package tests validate the cache mechanism and numerical safeguards, not
the quality of a pretrained language model. For a downstream evaluation,
compare Full KV, sliding-window KV, the same importance-selected archive
without delta, and an equal-byte importance-selected archive spending the
matrix allocation on extra KV. Use separate development and held-out
examples, score free generation and stopping, and measure actual peak
memory and end-to-end latency separately. Delta-specific gains and
full-model memory or speed improvements are not asserted here.

## Verification

```bash
python -m unittest tests.test_safe -v
python -m unittest tests.test_safe_torch -v  # optional trainable extra
python -m unittest discover -s tests -v
```

The tests independently calculate causal importance, the rejected-only
matrix recurrence, exact archive attention, ridge and the correction bound;
they also cover GQA, FP16 storage, long rolling streams, matched controls,
validation, empty cache and solve fallback.
