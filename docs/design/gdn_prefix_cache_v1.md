# Deferred GDN state with prefix caching

This document describes the V1 implementation that lets supported GDN
speculative-decoding requests use deferred state stores while prefix caching is
enabled.

## Scope

The capability guard currently requires CUDA, eager execution, one tensor and
data-parallel rank, synchronous scheduling, no KV transfer, no ReplaySSM, MTP
speculation with 1 to 8 draft tokens, `num_speculative_tokens + 1 <=
mamba_block_size`, equal 128-wide key and value heads, the CUDA or Triton GDN
decode route, and FP32 recurrent state. Unsupported configurations retain the
existing path. The verification window can cross at most one Mamba block
boundary.

The initial implementation targets single-GPU Qwen MTP workloads. ROCm and
other execution modes remain follow-up validation areas.

## State ownership

Each active deferred request receives three physical Mamba pages outside the
positional block table for each Mamba cache group.

- Private slot 0 holds the live recurrent and convolution state.
- Private slot 1 holds the raw post-convolution records for later replay.
- Private slot 2 holds a candidate boundary checkpoint.

The scheduler supplies these physical IDs with `NewRequestData`. At the start
of a deferred step, the runner initializes a new private live page from the
current canonical page. The recurrent kernels read the private live page,
replay accepted records from the stash, and write an accepted boundary
checkpoint to the candidate page when the verification window crosses a block
boundary.

## Boundary handling and publication

The metadata plan contains the private live page, stash page, source page,
replay count, one-based convolution checkpoint offset, and candidate page. The
CUDA and Triton recurrent kernels consume the same six-field plan. The
convolution update kernel writes the matching causal history into the candidate
page at the same boundary.

The cache manager records a pending boundary before the forward pass. After the
sampled output has been accepted, `KVCacheManager.cache_blocks(...,
step_finished=True)` commits the candidate by replacing the corresponding
positional block, frees the old private request block, and allocates a fresh
candidate page. A rejected or incomplete boundary remains private and is never
hashed. Request cleanup removes the pending descriptor and returns all three
private pages.

Publication occurs after the forward stream has completed, so all GDN layers
have produced their state before the block is offered to the shared prefix
cache. The pending descriptor and private pages are keyed by request ID. A
request slot is reset before a new request receives its page IDs, which prevents
an old candidate from being submitted after slot reuse.

## Verification

The metadata test covers the `p=126`, `T=4`, `B=128` boundary and continuing-row
replay descriptor. CUDA tests cover deferred recurrent updates, CUDA/Triton
cross-kernel execution, both convolution state layouts, candidate
convolution/recurrent snapshots, and rejection of an oversized replay window.
The end-to-end test uses `Qwen/Qwen3.5-0.8B-Base` with a real vLLM runner and
checks prefix reuse, continuation token IDs, and logprobs for both GDN kernels.

The focused GPU run used one NVIDIA GB10 with SM121 and CUDA 13.0. The exact
result was:

```text
38 passed, 49 warnings in 187.52s (0:03:07)
```

The focused test command was:

```bash
python -m pytest -v --disable-warnings --tb=short \
  tests/kernels/fla/test_fused_gdn_post_conv.py::test_fused_gdn_prefix_plan_rejects_window_larger_than_stash \
  tests/kernels/fla/test_fused_gdn_post_conv.py::test_deferred_prefix_checkpoint \
  tests/kernels/fla/test_fused_gdn_post_conv.py::test_fused_gdn_decode_post_conv_mtp_defer_spec_state \
  tests/kernels/fla/test_fused_gdn_post_conv.py::test_fused_gdn_decode_post_conv_mtp_defer_spec_state_cross_kernel \
  tests/kernels/mamba/test_causal_conv1d.py::test_spec_conv_checkpoint_window \
  tests/kernels/mamba/test_causal_conv1d.py::test_causal_conv1d_update_ragged_varlen \
  tests/v1/attention/test_gdn_metadata_builder.py::test_deferred_prefix_plan_marks_only_accepted_boundary \
  tests/v1/core/test_single_type_kv_cache_manager.py::test_mamba_deferred_candidate_commit_keeps_private_pages_owned \
  tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py::test_deferred_gdn_decode_checkpoint_branch
```

## Resource cost and limitations

The implementation reserves three block-pool pages per active deferred request
per Mamba cache group. Boundary work adds one recurrent full-state store and one
causal-convolution snapshot store per layer, with no accepted-path state copy.
The current guard excludes CUDA Graph capture, ROCm, quantized state, async
scheduling, parallel execution, KV transfer, ReplaySSM, and verification
windows that can cross more than one Mamba block.
