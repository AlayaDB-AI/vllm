# GDN deferred state with prefix caching

This note records the first FP32 GDN implementation for V1 prefix caching.

## Source and scope

- Checkout: `D:\Codex\AlayaJet-Core\vllm-src`
- Branch: `gdn-prefix-cache-v1`
- Baseline: `048e79116bea75ac5f17ef4f3fd667081382a417`
- PR reconstruction: the frozen `combined-pr.patch` for PR #61434 plus the
  incremental CUDA changes from PR #69160 were applied before this work.
- The implementation touches the GDN recurrent and convolution kernels, the
  Mamba V1 state runner, metadata, scheduler/cache lifecycle, and focused tests.

The capability guard currently requires CUDA, eager execution, one tensor/data
parallel rank, synchronous scheduling, no KV transfer, no ReplaySSM, MTP
speculation, `num_speculative_tokens + 1 <= mamba_block_size`, equal 128-wide
key/value heads, the CUDA or Triton GDN decode route, and FP32 state. Unsupported
configurations retain the existing path. The bound limits a verification step to
one Mamba block boundary.

## State ownership

Each deferred request receives three physical Mamba pages outside the positional
block table. Private slot 0 is the live recurrent and convolution state after the
first verification token. Private slot 1 stores the raw post-convolution records
for later verification tokens. Private slot 2 is a candidate boundary snapshot.
The scheduler supplies these physical IDs with `NewRequestData`.

At the start of a deferred step, the runner initializes a new private live page
from the current canonical page. The recurrent kernels read the private live page,
replay the accepted records from the stash, and write the accepted boundary
snapshot to the candidate page when the verification window crosses a block
boundary. Normal temporal migration is skipped for private rows, including the
accepted-count reset that would otherwise discard the replay position.

## Candidate publication

The metadata plan contains the private live page, stash page, source page, replay
count, one-based convolution checkpoint offset, and candidate page. The CUDA and
Triton recurrent kernels consume the same six-field plan. The convolution update
kernel writes the matching causal history into the candidate page at the same
boundary.

The cache manager records a pending boundary before the forward pass. After the
sampled output has been accepted, `KVCacheManager.cache_blocks(...,
step_finished=True)` commits the candidate by replacing the corresponding
positional block, frees the old private/request block, and allocates a fresh
candidate page. A rejected or incomplete boundary remains private and is never
hashed. Request cleanup drops pending descriptors and returns all three private
pages. Cache publication occurs after the forward stream has completed, so all
GDN layers have produced their state before the block is offered to the shared
prefix cache.

The pending descriptor and the three private pages are keyed by the request ID
until cleanup. A request slot is reset before a new request receives its page
IDs, and cleanup removes the pending descriptor before returning those pages, so
an old candidate cannot be submitted after slot reuse.

## Verification

The metadata test covers the `p=126`, `T=4`, `B=128` boundary and continuing-row
replay descriptor. CUDA tests cover deferred recurrent updates, CUDA/Triton
cross-kernel execution, and candidate convolution/recurrent snapshots. Static
validation completed locally with:

```powershell
.\.venv\Scripts\python.exe -m compileall -q vllm csrc tests
.\.venv\Scripts\ruff.exe check vllm csrc tests/kernels/fla/test_fused_gdn_post_conv.py
git diff --check
```

This checkout has no CUDA device and no compiled CUDA extension, so GPU kernels,
the true prefix-hit integration path, and end-to-end throughput were not run.
The extra resident memory is three block-pool pages per active deferred request
per Mamba cache group. Boundary work adds one recurrent full-state store and one
causal-convolution snapshot store per layer, with no accepted-path state copy.
The current guard also excludes CUDA Graph capture, ROCm, quantized state, async
scheduling, parallel execution, KV transfer, ReplaySSM, and verification windows
that can cross more than one Mamba block.
