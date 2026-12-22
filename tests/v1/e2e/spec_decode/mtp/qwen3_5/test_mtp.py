# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.models.utils import check_logprobs_close
from tests.utils import RemoteOpenAIServer, multi_gpu_marks, single_gpu_only
from vllm import SamplingParams, TokensPrompt
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Vector

from ...utils import (
    assert_request_outputs_match,
    compute_acceptance_len,
    compute_acceptance_rate,
    get_spec_decode_metric_value,
    get_test_prompts,
)
from .._correctness import check_mtp_correctness

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


class MTPInputRecorder:
    """Worker extension that observes draft inputs without changing them."""

    model_runner: "GPUModelRunner"

    def start_mtp_input_recording(self) -> None:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
        from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
            MultiModuleMTPSpeculator,
        )

        speculator = self.model_runner.speculator
        assert isinstance(speculator, MultiModuleMTPSpeculator)
        last_token_indices = speculator.last_token_indices
        self.mtp_inputs: list[tuple[list[int], list[int]]] = []

        def record_inputs(_module, _args, kwargs):
            if kwargs["spec_step_idx"] == 0:
                with gpu_sync_allowed():
                    count = int(last_token_indices[0].item()) + 1
                    ids = kwargs["input_ids"][:count].tolist()
                    positions = kwargs["positions"][:count].tolist()
                assert all(p >= 0 for p in positions), (
                    f"Invalid MTP replay inputs: ids={ids}, positions={positions}"
                )
                self.mtp_inputs.append((ids, positions))

        self.mtp_input_hook = speculator.model.register_forward_pre_hook(
            record_inputs, with_kwargs=True
        )

    def read_mtp_inputs(self) -> list[tuple[list[int], list[int]]]:
        self.mtp_input_hook.remove()
        return self.mtp_inputs


class DeferredGDNProbe:
    """Observe deferred activation and actual CUDA graph launches in the worker."""

    model_runner: "GPUModelRunner"

    def start_deferred_probe(
        self, trim_adaptive_budget: bool = False
    ) -> dict[str, int | bool]:
        runner = self.model_runner
        layers = runner.vllm_config.compilation_config.static_forward_context.values()
        flags = [
            layer.defer_gdn_spec_state
            for layer in layers
            if hasattr(layer, "defer_gdn_spec_state")
        ]
        self.target_graph_replays = 0
        manager = runner.cudagraph_manager
        assert manager is not None
        self.original_target_fullgraph = manager.run_fullgraph

        def observe_target_fullgraph(desc):
            result = self.original_target_fullgraph(desc)
            self.target_graph_replays += 1
            return result

        self.target_graph_patch = patch.object(
            manager, "run_fullgraph", side_effect=observe_target_fullgraph
        )
        self.target_graph_patch.start()
        self.adaptive_steps = 0
        self.adaptive_trimmed_steps = 0
        self.adaptive_budgets: set[int] = set()
        adaptive = runner.adaptive_verification
        if trim_adaptive_budget:
            assert adaptive is not None
            # Price verification past one draft prohibitively, so the real
            # adaptive selector exercises shorter windows on every device.
            adaptive.set_cost_curves(
                [(1, 1.0), (4, 1.0)],
                [(1, 1.0), (2, 1.0), (3, 1e6), (16, 1e6)],
            )
        if adaptive is not None:
            original_budget = adaptive.get_num_tokens

            def observe_budget(*args, **kwargs):
                result = original_budget(*args, **kwargs)
                assert adaptive is not None
                budget = adaptive._batch_budget
                assert budget is not None
                scheduled, _, admitted = budget
                self.adaptive_steps += 1
                scheduled_total = (
                    sum(scheduled.values())
                    if hasattr(scheduled, "values")
                    else int(scheduled.sum())
                )
                self.adaptive_trimmed_steps += admitted < scheduled_total
                self.adaptive_budgets.add(admitted)
                return result

            self.adaptive_probe_patch = patch.object(
                adaptive, "get_num_tokens", side_effect=observe_budget
            )
            self.adaptive_probe_patch.start()
        self.deferred_profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        )
        self.deferred_profiler.__enter__()
        return {
            "gdn_layers": len(flags),
            "deferred_layers": sum(flags),
            "async_scheduling": runner.vllm_config.scheduler_config.async_scheduling,
            "adaptive_verification": adaptive is not None,
        }

    def finish_deferred_probe(self) -> dict[str, int]:
        self.target_graph_patch.stop()
        if self.model_runner.adaptive_verification is not None:
            self.adaptive_probe_patch.stop()
        self.deferred_profiler.__exit__(None, None, None)
        launches = sum(
            event.count
            for event in self.deferred_profiler.key_averages()
            if event.key in ("cudaGraphLaunch", "hipGraphLaunch")
        )
        return {
            "target_fullgraph_replays": self.target_graph_replays,
            "device_graph_launches": launches,
            "adaptive_verification_steps": self.adaptive_steps,
            "adaptive_trimmed_steps": self.adaptive_trimmed_steps,
            "adaptive_budget_variants": len(self.adaptive_budgets),
            "adaptive_max_budget": max(self.adaptive_budgets, default=0),
        }


def _add_random_mtp_module(model_name: str, path: Path) -> Path:
    """Copy of `model_name` with a second MTP module of random weights."""
    src = Path(download_weights_from_hf(model_name, None, allow_patterns=["*"]))
    for file in src.iterdir():
        if file.name not in ("config.json", "model.safetensors.index.json"):
            (path / file.name).symlink_to(file)
    config = json.loads((src / "config.json").read_text())
    config["text_config"]["mtp_num_hidden_layers"] = 2
    (path / "config.json").write_text(json.dumps(config))

    index = json.loads((src / "model.safetensors.index.json").read_text())
    generator = torch.Generator().manual_seed(0)
    module_1 = {}
    for name, shard in index["weight_map"].items():
        if name.startswith("mtp.layers.0."):
            with safe_open(src / shard, framework="pt") as f:
                weight = f.get_tensor(name)
            module_1[name.replace("layers.0.", "layers.1.")] = torch.randn(
                weight.shape, generator=generator
            ).to(weight.dtype)
    save_file(module_1, path / "mtp_module_1.safetensors")
    index["weight_map"].update(dict.fromkeys(module_1, "mtp_module_1.safetensors"))
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


@single_gpu_only
def test_mtp_draft_steps_use_their_own_module(
    sampling_config: SamplingParams,
    tmp_path: Path,
    vllm_runner,
):
    """With two MTP modules, draft step 2 must run module 1, also with the
    default drafter CUDA graphs. Module 1 has random weights, so its drafts are
    rejected while module 0's are still accepted."""
    model = _add_random_mtp_module("Qwen/Qwen3.5-0.8B-Base", tmp_path)
    with vllm_runner(
        str(model),
        block_size=None,
        enable_chunked_prefill=None,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 2,
            # Also covers get_top_tokens(..., spec_step_idx) on this path.
            "use_local_argmax_reduction": True,
        },
        disable_log_stats=False,
    ) as runner:
        runner.llm.chat(get_test_prompts(mm_enabled=False), sampling_config)
        metrics = runner.llm.get_metrics()

    num_drafts = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
    accepted_per_pos = next(
        m.values
        for m in metrics
        if isinstance(m, Vector)
        and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
    )
    step_1, step_2 = (accepted / num_drafts for accepted in accepted_per_pos)
    assert step_1 > 0.3, f"module 0 acceptance {step_1:.3f}"
    assert step_2 < 0.05, f"module 1 acceptance {step_2:.3f}: module 0 was reused"


@single_gpu_only
def test_multi_module_mtp_reused_slot_has_only_current_request_inputs(
    tmp_path: Path,
    vllm_runner,
):
    """A short request must not re-prefill its slot's previous occupant."""
    model = _add_random_mtp_module("Qwen/Qwen3.5-0.8B-Base", tmp_path)
    with vllm_runner(
        str(model),
        block_size=None,
        max_model_len=256,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        worker_extension_cls=f"{__name__}.MTPInputRecorder",
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 4,
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_rates": [0.0] * 4,
        },
    ) as runner:
        llm = runner.llm
        llm.generate(
            [TokensPrompt(prompt_token_ids=list(range(9001, 9007)))],
            SamplingParams(
                temperature=0,
                max_tokens=8,
                ignore_eos=True,
                allowed_token_ids=[9007],
            ),
        )
        llm.collective_rpc("start_mtp_input_recording")
        output = llm.generate(
            [TokensPrompt(prompt_token_ids=[5000, 5001])],
            SamplingParams(
                temperature=0,
                max_tokens=8,
                ignore_eos=True,
                allowed_token_ids=[42],
            ),
        )[0]
        (draft_inputs,) = llm.collective_rpc("read_mtp_inputs")
        assert [tuple(item) for item in draft_inputs[:2]] == [
            ([5001, 42], [0, 1]),
            ([5001, 42, 42], [0, 1, 2]),
        ]
        assert list(output.outputs[0].token_ids) == [42] * 8


@pytest.mark.parametrize(
    ["model_setup", "mm_enabled", "expected_accuracy_threshold"],
    [
        (
            ("mtp", "Qwen/Qwen3.5-0.8B-Base", 1, None),
            False,
            0.20,
        ),  # hybrid + MTP, ref: ~34%-35%
    ],
    ids=["qwen3_5-hybrid"],
)
@single_gpu_only
def test_mtp_correctness(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_setup: tuple[str, str, int, str | None],
    mm_enabled: bool,
    expected_accuracy_threshold: float,
    vllm_runner,
):
    check_mtp_correctness(
        monkeypatch,
        sampling_config,
        model_setup,
        mm_enabled,
        expected_accuracy_threshold,
        vllm_runner,
    )


@single_gpu_only
def test_mtp_draft_temperature_scale_preserves_greedy_target(vllm_runner):
    """Scaling draft temperatures preserves greedy target tokens and logprobs."""
    model = "Qwen/Qwen3.5-0.8B-Base"
    prompts = [
        "The capital of France is",
        "Write a short story about a robot:",
        "Explain why the sky is blue:",
        "The first ten prime numbers are",
    ]
    params = SamplingParams(
        temperature=0, seed=42, max_tokens=32, ignore_eos=True, logprobs=5
    )
    results = {}
    for scale in (None, 0.0, 0.5):
        spec_config = {
            "method": "mtp",
            "model": model,
            "num_speculative_tokens": 3,
            "draft_sample_method": "greedy" if scale is None else "probabilistic",
        }
        if scale is not None:
            spec_config["draft_temperature_scale"] = scale
        with vllm_runner(
            model,
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=256,
            max_num_seqs=len(prompts),
            speculative_config=spec_config,
            disable_log_stats=False,
            limit_mm_per_prompt={"image": 0, "video": 0},
        ) as runner:
            outputs = runner.llm.generate(prompts, params)
            assert compute_acceptance_rate(runner.llm.get_metrics()) > 0
        results[scale] = [
            (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
            for o in outputs
        ]
    for scale in (0.0, 0.5):
        check_logprobs_close(
            outputs_0_lst=results[None],
            outputs_1_lst=results[scale],
            name_0="greedy_draft",
            name_1=f"draft_temperature_scale={scale}",
        )


@pytest.mark.parametrize(
    "connector", ["OffloadingConnector", "SimpleCPUOffloadConnector"]
)
@single_gpu_only
def test_qwen3_5_mtp_prefix_cache_reuses_last_safe_block(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner,
    connector,
):
    """Enabling a connector preserves MTP local-cache hits and model outputs."""
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=32,
        logprobs=5,
    )

    monkeypatch.setenv("VLLM_MLA_DISABLE", "1")
    with vllm_runner(
        model_name="Qwen/Qwen3.5-0.8B-Base",
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_model_len=2048,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 1,
            "max_model_len": 2048,
        },
        kv_transfer_config={
            "kv_connector": connector,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": 512 << 20,
            },
        },
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as runner:
        llm = runner.get_llm()
        assert llm.llm_engine.vllm_config.cache_config.prefix_match_unit is None
        block_size = (
            llm.llm_engine.vllm_config.cache_config.effective_attention_block_size
        )
        assert block_size is not None
        prompt_len = 2 * block_size + 1

        tokenizer = llm.get_tokenizer()
        source = (
            "The following context is intentionally repeated to exercise prefix "
            "caching. " * 300
        ) + "Explain why deterministic inference should be reproducible."
        prompt_token_ids = tokenizer.encode(source)[-prompt_len:]
        assert len(prompt_token_ids) == prompt_len
        prompt = TokensPrompt(prompt_token_ids=prompt_token_ids)

        cold_output = llm.generate([prompt], sampling_params)[0]
        warm_output = llm.generate([prompt], sampling_params)[0]

        assert cold_output.num_cached_tokens == 0
        max_safe_hit = 2 * block_size
        # The hash lookahead holds back only the last prompt token.
        assert warm_output.num_cached_tokens == max_safe_hit

        cold_completion = cold_output.outputs[0]
        warm_completion = warm_output.outputs[0]
        assert cold_completion.token_ids == warm_completion.token_ids
        check_logprobs_close(
            outputs_0_lst=[
                (
                    list(cold_completion.token_ids),
                    cold_completion.text,
                    cold_completion.logprobs,
                )
            ],
            outputs_1_lst=[
                (
                    list(warm_completion.token_ids),
                    warm_completion.text,
                    warm_completion.logprobs,
                )
            ],
            name_0="cold_mtp",
            name_1="warm_mtp",
            always_check_logprobs=True,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expert_parallel",
    [
        pytest.param(False, id="noep", marks=multi_gpu_marks(num_gpus=2)),
        pytest.param(True, id="ep", marks=multi_gpu_marks(num_gpus=2)),
    ],
)
async def test_moe_mtp_dp_survives_idle_transitions(expert_parallel: bool):
    """An idle DP replica must preserve the target's MTP query-length agreement."""
    model = "Qwen/Qwen3.6-35B-A3B-FP8"
    args = [
        "--served-model-name",
        "moe-mtp-dp",
        "--load-format",
        "dummy",
        "--hf-overrides",
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 4,
                    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                }
            }
        ),
        "--data-parallel-size",
        "2",
        "--data-parallel-size-local",
        "2",
        "--distributed-executor-backend",
        "mp",
        "--disable-custom-all-reduce",
        "--language-model-only",
        "--attention-backend",
        "TRITON_ATTN",
        "--gdn-prefill-backend",
        "triton",
        "--moe-backend",
        "triton",
        "--no-enable-prefix-caching",
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "256",
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.80",
        "--compilation-config",
        '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "--speculative-config",
        json.dumps(
            {
                "method": "mtp",
                "num_speculative_tokens": 3,
                "enable_adaptive_verification": True,
                "use_local_argmax_reduction": False,
            }
        ),
    ]
    if expert_parallel:
        args += [
            "--enable-expert-parallel",
            "--all2all-backend",
            "allgather_reducescatter",
        ]
    with RemoteOpenAIServer(
        model,
        args,
        env_dict={
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_USE_DEEP_GEMM": "0",
            "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": "512",
        },
        max_wait_seconds=900,
    ) as server:
        async with (
            server.get_async_client(timeout=120) as client,
            httpx.AsyncClient(timeout=30) as health,
        ):

            async def generate(index: int):
                response = await client.completions.create(
                    model="moe-mtp-dp",
                    prompt=f"Request {index}: continue.",
                    temperature=0,
                    max_tokens=64,
                    extra_body={
                        "ignore_eos": True,
                        "allowed_token_ids": [42],
                        "return_token_ids": True,
                    },
                )
                assert response.choices[0].token_ids == [42] * 64

            # Shrinking the load leaves a replica idle; the next wave resumes it.
            for count in (32, 1, 8):
                await asyncio.gather(*(generate(i) for i in range(count)))
                response = await health.get(server.url_for("health"))
                assert response.status_code == 200, response.text


@pytest.mark.parametrize("model_name", ["Qwen/Qwen3.5-0.8B-Base"])
@pytest.mark.parametrize(
    (
        "enforce_eager",
        "async_scheduling",
        "num_spec_tokens",
        "retention",
        "expected_deferred",
        "connector",
        "adaptive",
        "trim_adaptive_budget",
    ),
    [
        pytest.param(True, False, 3, 0, True, None, False, False, id="eager-sync"),
        pytest.param(False, False, 3, 0, True, None, False, False, id="graph-sync"),
        pytest.param(True, True, 3, 0, True, None, False, False, id="eager-async"),
        pytest.param(False, True, 3, 0, True, None, False, False, id="graph-async"),
        pytest.param(
            False, True, 3, 0, True, None, True, False, id="graph-async-adaptive"
        ),
        pytest.param(
            False, True, 3, 0, True, None, True, True, id="graph-async-adaptive-trim"
        ),
        pytest.param(
            False,
            True,
            14,
            None,
            True,
            None,
            False,
            False,
            id="graph-async-mtp14-dense",
        ),
        pytest.param(
            False,
            True,
            15,
            0,
            False,
            None,
            False,
            False,
            id="graph-async-mtp15-fallback",
        ),
        pytest.param(
            False,
            True,
            3,
            0,
            True,
            "OffloadingConnector",
            False,
            False,
            id="graph-async-offload",
        ),
        pytest.param(
            False,
            True,
            3,
            0,
            True,
            "SimpleCPUOffloadConnector",
            False,
            False,
            id="graph-async-cpu-offload",
        ),
    ],
)
@single_gpu_only
def test_deferred_gdn_decode_prefix_hit_matches_cold_cache(
    vllm_runner,
    monkeypatch,
    model_name,
    enforce_eager,
    async_scheduling,
    num_spec_tokens,
    retention,
    expected_deferred,
    connector,
    adaptive,
    trim_adaptive_budget,
):
    """A checkpoint produced during decode survives continued decoding and reuse."""
    if current_platform.is_rocm():
        monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "triton")
    with vllm_runner(
        model_name,
        max_model_len=2048,
        max_num_seqs=4,
        enable_prefix_caching=True,
        mamba_ssm_cache_dtype="float32",
        prefix_cache_retention_interval=retention,
        attention_backend="TRITON_ATTN",
        enforce_eager=enforce_eager,
        async_scheduling=async_scheduling,
        limit_mm_per_prompt={"image": 0, "video": 0},
        worker_extension_cls=f"{__name__}.DeferredGDNProbe",
        kv_transfer_config=None
        if connector is None
        else {
            "kv_connector": connector,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"cpu_bytes_to_use": 512 << 20},
        },
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": num_spec_tokens,
            "enable_adaptive_verification": adaptive,
        },
        compilation_config={"cudagraph_capture_sizes": [4, 8, 16]},
    ) as runner:
        llm = runner.llm
        (status,) = llm.collective_rpc(
            "start_deferred_probe", args=(trim_adaptive_budget,)
        )
        assert status["gdn_layers"] > 0
        # For K=V=128, PR69160's existing stash holds at most 14 records.
        assert status["deferred_layers"] == (
            status["gdn_layers"] if expected_deferred else 0
        )
        assert status["async_scheduling"] == async_scheduling
        assert status["adaptive_verification"] == adaptive
        block_size = llm.llm_engine.vllm_config.cache_config.mamba_block_size
        assert block_size is not None
        tokenizer = llm.get_tokenizer()
        source = tokenizer.encode(
            "Write a detailed explanation of prime numbers. " * 200
        )
        prompt_ids = source[: block_size - 2]
        producer = llm.generate(
            [TokensPrompt(prompt_token_ids=prompt_ids)],
            SamplingParams(temperature=0, ignore_eos=True, max_tokens=block_size + 18),
        )[0]
        # Both full blocks include generated tokens; neither is a prefill checkpoint.
        checkpoint_prefix = (
            prompt_ids + list(producer.outputs[0].token_ids)[: block_size + 3]
        )
        # MTP prefix hashes include the following token as hash lookahead.
        assert len(checkpoint_prefix) == 2 * block_size + 1
        consumer = TokensPrompt(
            prompt_token_ids=checkpoint_prefix
            + tokenizer.encode("\nNow explain how this relates to cryptography.")
        )
        params = SamplingParams(
            temperature=0, ignore_eos=True, max_tokens=32, logprobs=5
        )
        warm = llm.generate([consumer], params)[0]
        assert warm.num_cached_tokens is not None
        assert warm.num_cached_tokens >= 2 * block_size
        assert llm.reset_prefix_cache()
        cold = llm.generate([consumer], params)[0]
        assert cold.num_cached_tokens == 0
        check_logprobs_close(
            outputs_0_lst=[
                (
                    list(warm.outputs[0].token_ids),
                    warm.outputs[0].text,
                    warm.outputs[0].logprobs,
                )
            ],
            outputs_1_lst=[
                (
                    list(cold.outputs[0].token_ids),
                    cold.outputs[0].text,
                    cold.outputs[0].logprobs,
                )
            ],
            name_0="decode_prefix_hit",
            name_1="cold_prefix",
            always_check_logprobs=True,
        )
        (graph_launches,) = llm.collective_rpc("finish_deferred_probe")
        print({"activation": status, "graphs": graph_launches})
        if adaptive:
            assert graph_launches["adaptive_verification_steps"] > 0
        if trim_adaptive_budget:
            assert graph_launches["adaptive_trimmed_steps"] > 0
            assert graph_launches["adaptive_max_budget"] == 1
        if not enforce_eager:
            assert graph_launches["target_fullgraph_replays"] > 0
            assert graph_launches["device_graph_launches"] > 0


@single_gpu_only
def test_mtp_draft_lm_head_quantization(
    sampling_config: SamplingParams,
    vllm_runner,
):
    """A quantized draft copy of the shared lm_head only changes drafting:
    greedy outputs match stock MTP and acceptance stays within 10%."""
    prompts = get_test_prompts(mm_enabled=False)
    results = {}
    quants = [None, "fp8_per_channel"]
    if current_platform.is_cuda():  # NVFP4 needs a CUDA W4A16 kernel.
        quants.append("nvfp4_weight_only")
    for quant in quants:
        with vllm_runner(
            "Qwen/Qwen3.5-0.8B-Base",
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=2048,
            limit_mm_per_prompt={"image": 0, "video": 0},
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            quantization_config={"draft_lm_head": quant} if quant else None,
            disable_log_stats=False,
        ) as runner:
            outputs = runner.llm.chat(prompts, sampling_config)
            results[quant] = (outputs, compute_acceptance_len(runner.llm.get_metrics()))

    ref_outputs, ref_al = results.pop(None)
    for quant, (outputs, al) in results.items():
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            # Not bit-exact: a different acceptance length changes the target's
            # verify batch shapes, which can flip a near-tied greedy token.
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context=f"draft_lm_head={quant}",
        )
        assert al >= 0.9 * ref_al, (
            f"{quant}: acceptance length {al:.3f} vs {ref_al:.3f}"
        )


@single_gpu_only
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="nvfp4 needs a CUDA W4A16 kernel"
)
def test_mtp_draft_lm_head_quantization_survives_sleep_and_reload(
    sampling_config: SamplingParams,
    vllm_runner,
):
    """The quantized draft head is derived from the target head: it must come
    back intact after a level 1 sleep and be re-derived after a target weight
    reload, so outputs and acceptance match the run before."""
    prompts = get_test_prompts(mm_enabled=False)
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B-Base",
        block_size=None,
        enable_chunked_prefill=None,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
            "draft_lm_head_quantization": "nvfp4",
        },
        enable_sleep_mode=True,
        disable_log_stats=False,
    ) as runner:
        llm = runner.llm

        def run():
            before = llm.get_metrics()
            outputs = llm.chat(prompts, sampling_config)
            return outputs, compute_acceptance_len(llm.get_metrics(), before)

        ref_outputs, ref_al = run()

        llm.sleep(level=1)
        llm.wake_up()
        outputs, al = run()
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context="after level 1 sleep",
        )
        assert al == pytest.approx(ref_al, rel=0.03)

        llm.collective_rpc("reload_weights")
        outputs, al = run()
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context="after weight reload",
        )
        assert al == pytest.approx(ref_al, rel=0.03)
