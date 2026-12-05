# Deferred GDN with prefix-cache boundary alignment

This change keeps the deferred Gated DeltaNet (GDN) state layout from
PR #69160 when prefix caching is enabled. It does not add candidate pages or a new
cache-publication protocol.

## Boundary rule

For a speculative decode row, let `p` be the number of target-model tokens
confirmed before the row and let `B` be the Mamba block size. The sampler caps
the number of tokens committed from the row to

```text
B - ((p + 1) % B)
```

The cap is applied after ordinary rejection sampling and residual resampling,
before logprobs and sampling masks are built. It keeps a valid prefix of the
sampled output, so the existing post-update, pipeline-parallel broadcast,
async output, drafter, and scheduler rollback paths all consume the same
length. Rows that are prefilling or do not use deferred GDN retain the normal
speculative window limit.

This makes a cache boundary the first target-model input of the next step. The
base token processed at that boundary is therefore the first token in the
deferred window, and its state is already written by the slot-0 protocol from
PR #69160.

## State migration

During a Mamba block migration, ordinary Mamba temporal state copies use
`accepted - 1` to select a per-token state column. Deferred GDN moves the
recurrent state from slot 0, the stash from slot 1, and the complete convolution
buffer without shifting it. The next GDN forward consumes the previous accepted
offset once. Two ordered copy launches preserve overlapping source slots in
either migration direction.

The existing postprocess acceptance snapshot supplies the deferred replay count.
Ordinary Mamba layers continue to use the existing counter, including its reset
after migration. Per-layer metadata selects the deferred copies and per-builder
attention metadata selects the appropriate counter.

When the accepted boundary token is processed, the existing Mamba postprocess
path copies the canonical state into the block table. Prefix-cache publication,
block ownership, page allocation, and request cleanup remain unchanged.

The implementation preserves the existing PR #69160 deferred-state capacity,
FP32 state requirement, kernel compatibility checks, and cache-page budget.
It does not reduce speculative state allocation in this change.

The cap is computed from actual device sequence/query lengths and indexed by
persistent request slot before sampling shards select their rows. Pipeline
stages agree on whether any stage needs the cap during initialization. Adaptive
acceptance estimation treats a boundary-limited result as censored, so discarded
drafts do not become false rejection labels.

## Validation status

GB10 validation currently includes 297 focused GPU tests, 20 native deferred
CUDA/Triton tests, and real decode-produced prefix hits in eager/graph and
sync/async execution. The matrix also covers 14 drafts with dense retention,
the existing 15-draft capacity fallback, and two KV-offload connector
configurations. Graph cases observe target-model FULL replay and device graph
launches. A controlled adaptive test uses the existing cost-curve API to select
one draft, observes 334 shortened windows, and passes the same prefix-hit/cold
reference checks under graph and async execution.

The serial 27B greedy Spec-Bench comparison covers all 480 questions and 560
turns. Both arms produce identical token IDs for all 177,220 output tokens from
identical prompt IDs, with a 1024-token output limit and normal EOS handling.
This does not guarantee identical greedy output for every workload: changing
accepted lengths changes the decode trajectory. In the first serial long-output
comparison, 8 of 16 requests differ from the baseline. A control retaining
per-token GDN stores with the same boundary cap reproduces all 16 v2 sequences
exactly, including those differences. The native CUDA comparisons separately
require bit-identical outputs and slot-0 states for both contiguous 16/32-head
states and the 27B model's padded 16/48-head layout.

Two serving repetitions use the same 32 GiB cache budget, 1600 actual cached
tokens, and 16 GovReport-derived requests with 9815 prompt tokens and 4096 output
tokens per concurrency. Async scheduling and target-model FULL graph replay are
observed in both arms, with no preemptions during timing.

| Concurrency | Baseline tokens/s | Boundary cap tokens/s | Change | Baseline TPOT ms | Boundary cap TPOT ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.91 | 30.27 | +1.20% | 32.54 | 32.14 |
| 4 | 89.73 | 93.94 | +4.70% | 42.22 | 40.05 |
| 8 | 135.17 | 147.02 | +8.77% | 54.17 | 49.98 |
| 16 | 184.15 | 205.42 | +11.55% | 74.37 | 65.91 |

These are two-run means for this serving workload, not a LongBench quality
score. The cap also slightly reduces effective acceptance length. Concurrent
greedy outputs can differ across arms and repetitions; the serial capped
per-token control above does not explain every concurrent difference.
Validation used one GB10: multi-GPU TP/PP, ROCm/XPU, and connector combinations
outside the tested matrix remain unverified. No new configuration guards or
cache-allocation reductions are introduced.
