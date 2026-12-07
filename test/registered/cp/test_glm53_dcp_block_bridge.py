"""GLM-5.3 DCP4/PCP4 + two real external block-draft contracts; CPU only."""

import argparse
import json
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.arg_groups import cuda_graph_hook, parallel_hook, speculative_hook
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.model_overrides.deepseek_v2 import _deepseek_family_overrides
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.serving_hook import handle_missing_default_values
from sglang.srt.configs.attention_execution import attention_dcp_size
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend as be
from sglang.srt.layers.attention.dsa.dsa_dcp_interleave import (
    heads_to_rows,
    is_target_prefill,
    rows_to_heads,
)
from sglang.srt.layers.dcp.metadata import DecodeContextParallelMetadata
from sglang.srt.layers.layer_boundary.stage import StageBoundary
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.mem_cache import memory_pool as mem
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode as Capture
from sglang.srt.model_executor.forward_mode import ForwardMode as Mode
from sglang.srt.models import deepseek_v2 as glm
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import dflash_worker_v2 as df
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
LAYERS = {"DFLASH": [5, 19, 33, 47, 61, 75], "DSPARK": [1, 19, 38, 57, 74]}


def _checkpoint(algo):
    root = os.getenv("GLM53_BRIDGE_CONFIG_ROOT")
    if root:
        return json.loads(
            (
                Path(root)
                / ("dflash2" if algo == "DFLASH" else "dspark")
                / "config.json"
            ).read_text()
        )
    dflash = algo == "DFLASH"
    decoder = dict(
        model_type="qwen3",
        hidden_size=6144,
        intermediate_size=12288,
        head_dim=128 if dflash else 64,
        num_attention_heads=64,
        num_key_value_heads=8 if dflash else 64,
        num_hidden_layers=6 if dflash else 3,
        sliding_window=2048,
        use_sliding_window=True,
        layer_types=["sliding_attention"] * (6 if dflash else 3),
        vocab_size=154880,
        max_position_embeddings=1048576,
        dtype="bfloat16",
    )
    if dflash:
        return dict(
            **decoder,
            architectures=["DFlash2DraftModel"],
            is_causal=False,
            num_target_layers=78,
            dflash_config=dict(
                block_size=8,
                conv_group_size=16,
                conv_kernel_size=2,
                selector_rank=256,
                selector_top_k=16,
                mask_token_id=154856,
                target_layer_ids=LAYERS[algo],
            ),
        )
    return dict(
        architectures=["DSparkDraftModel"],
        transformer_layer_config=decoder,
        block_size=8,
        dtype="bfloat16",
        markov_rank=256,
        markov_head_type="vanilla",
        sample_from_anchor=True,
        sliding_window_non_causal=False,
        mask_token_id=154856,
        aux_hidden_state_layer_ids=[2, 20, 39, 58, 75],
    )


def _target():
    root = os.getenv("GLM53_BRIDGE_CONFIG_ROOT")
    if root:
        return NS(**json.loads((Path(root) / "target/config.json").read_text()))
    return NS(
        architectures=["GlmMoeDsaForCausalLM"],
        model_type="glm_moe_dsa",
        quantization_config={"quant_method": "quark"},
        num_hidden_layers=78,
        hidden_size=6144,
        vocab_size=154880,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        index_n_heads=32,
        num_nextn_predict_layers=1,
        index_topk=2048,
    )


class TestExternalBridgeLaunch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(cls.parser)

    @contextmanager
    def parsed(self, algo, *, extra=(), mutate=None, hybrid=True):
        with tempfile.TemporaryDirectory() as td:
            target, draft = Path(td) / "target", Path(td) / "draft"
            target.mkdir()
            draft.mkdir()
            hf = _target()
            # The target is carried as a fixture; the draft goes all the way
            # through get_config and ModelConfig.from_server_args without mocks.
            raw = _checkpoint(algo if algo in LAYERS else "DFLASH")
            if mutate is not None:
                mutate(raw)
            (draft / "config.json").write_text(json.dumps(raw))
            args = ServerArgs.from_cli_args(
                self.parser.parse_args(
                    [
                        "--device",
                        "cuda",
                        "--model-path",
                        str(target),
                        "--tensor-parallel-size",
                        "4",
                        "--expert-parallel-size",
                        "4",
                        "--decode-context-parallel-size",
                        "4",
                        "--max-running-requests",
                        "128",
                        "--cuda-graph-max-bs-decode",
                        "64",
                        "--kv-cache-dtype",
                        "fp8_e4m3",
                        "--dsa-prefill-backend",
                        "triton",
                        "--dsa-decode-backend",
                        "triton",
                        "--speculative-algorithm",
                        algo,
                        *(
                            ["--speculative-draft-model-path", str(draft)]
                            if algo in LAYERS
                            else []
                        ),
                        *(["--enable-dsa-dcp-prefill-cp"] if hybrid else []),
                        *extra,
                    ]
                )
            )
            cfg = NS(hf_config=hf, hf_text_config=hf, is_multimodal=False)
            with (
                override_platform(
                    is_hip=True,
                    is_gfx95=True,
                    is_musa=False,
                    is_npu=False,
                    is_xpu=False,
                ),
                patch(
                    "sglang.kernels.arch.current_arch",
                    return_value=NS(hip=NS(gcn_arch="gfx950")),
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.aiter_can_use_preshuffle_paged_mqa",
                    return_value=True,
                ),
                patch.object(cuda_graph_hook, "model_config_of", return_value=cfg),
                patch.object(parallel_hook, "model_config_of", return_value=cfg),
                patch.object(speculative_hook, "model_config_of", return_value=cfg),
                envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
                envs.SGLANG_OPT_USE_TOPK_V2.override(True),
                envs.SGLANG_DSA_FUSE_TOPK.override(True),
            ):
                handle_missing_default_values(args)
                cuda_graph_hook.parse_cuda_graph_config(args)
                cuda_graph_hook.apply_cuda_graph_compatibility(args)
                declare_resolution(
                    args, "target-defaults", **_deepseek_family_overrides(args, hf)
                )
                yield args

    def test_native_inference_of_8_and_9_from_actual_draft(self):
        for algo in LAYERS:
            width = 8 if algo == "DFLASH" else 9
            flag = (
                "--speculative-dflash-block-size"
                if algo == "DFLASH"
                else "--speculative-dspark-block-size"
            )
            for extra in (
                [],
                [
                    "--quantization",
                    "quark",
                    "--speculative-draft-attention-backend",
                    "triton",
                    "--speculative-draft-model-quantization",
                    "unquant",
                ],
                [flag, "8", "--speculative-num-draft-tokens", str(width)],
            ):
                with (
                    self.subTest(algo=algo, extra=extra),
                    self.parsed(algo, extra=extra) as a,
                ):
                    before = resolved_view(a)
                    self.assertIsNone(before.speculative_eagle_topk)
                    parallel_hook.handle_context_parallelism(a)
                    self.assertIsNone(resolved_view(a).speculative_num_steps)
                    speculative_hook.handle_speculative_decoding(a)
                    v = resolved_view(a)
                    self.assertEqual(
                        (
                            v.speculative_algorithm,
                            v.speculative_num_steps,
                            v.speculative_eagle_topk,
                            v.speculative_num_draft_tokens,
                        ),
                        (algo, 1, 1, width),
                    )
                    self.assertEqual(
                        (v.tp_size, v.ep_size, v.dcp_size, v.attn_cp_size), (4, 4, 4, 1)
                    )
                    self.assertFalse(v.enable_hierarchical_cache)
                    self.assertIn(
                        v.speculative_draft_attention_backend, (None, "triton")
                    )
                    self.assertIsNone(v.speculative_draft_model_quantization)

    def test_native_mtp_is_never_rewritten_by_bridge(self):
        explicit = ["--speculative-num-steps", "5", "--speculative-eagle-topk", "1"]
        for algo, extra in (
            ("EAGLE", explicit),
            ("NEXTN", explicit + ["--speculative-num-draft-tokens", "6"]),
        ):
            with self.parsed(algo, extra=extra) as a:
                parallel_hook.handle_context_parallelism(a)
                speculative_hook.handle_speculative_decoding(a)
                v = resolved_view(a)
                self.assertEqual(
                    (
                        v.speculative_algorithm,
                        v.speculative_num_steps,
                        v.speculative_eagle_topk,
                        v.speculative_num_draft_tokens,
                    ),
                    ("EAGLE", 5, 1, 6),
                )
        with self.parsed("EAGLE") as a:
            parallel_hook.handle_context_parallelism(a)
            with self.assertRaisesRegex(ValueError, "5/1/6"):
                speculative_hook.handle_speculative_decoding(a)
            # The normal chooser returns 3/1/4 on GLM. No bridge override or
            # fabricated width is allowed just to pass the C64 gate.
            self.assertEqual(resolved_view(a).speculative_num_draft_tokens, 4)

    def test_reject_raw_coercions_wrong_resolved_width_and_checkpoint(self):
        for algo in LAYERS:
            wrong = 9 if algo == "DFLASH" else 8
            for extra, mutate in (
                (["--speculative-num-draft-tokens", str(wrong)], None),
                (["--speculative-eagle-topk", "2"], None),
                (["--speculative-num-steps", "5"], None),
                (
                    [
                        "--speculative-dspark-block-size"
                        if algo == "DFLASH"
                        else "--speculative-dflash-block-size",
                        "8",
                    ],
                    None,
                ),
                (["--speculative-draft-attention-backend", "fa3"], None),
                (["--speculative-draft-model-quantization", "quark"], None),
                (
                    ["--quantization", "quark"],
                    None,
                ),  # omitted draft quant inherits target, not BF16
                (["--dtype", "float16"], None),
                ([], lambda j: j.update(dtype="float16")),
                (
                    ["--speculative-draft-model-quantization", "unquant"],
                    lambda j: j.update(
                        quantization_config={
                            "quant_method": "fp8",
                            "activation_scheme": "dynamic",
                        }
                    ),
                ),
                (
                    [],
                    lambda j: (
                        j["dflash_config"].update(selector_rank=128)
                        if algo == "DFLASH"
                        else j.update(markov_rank=32)
                    ),
                ),
                (
                    [],
                    lambda j: (
                        j["dflash_config"].update(
                            target_layer_ids=[5, 19, 33, 47, 62, 75]
                        )
                        if algo == "DFLASH"
                        else j.update(sample_from_anchor=False)
                    ),
                ),
                (
                    [],
                    lambda j: (
                        j.update(is_causal=True)
                        if algo == "DFLASH"
                        else j["transformer_layer_config"].update(num_key_value_heads=8)
                    ),
                ),
                (
                    [
                        "--speculative-num-draft-tokens",
                        str(8 if algo == "DFLASH" else 9),
                    ],
                    lambda j: (
                        j["dflash_config"].pop("block_size")
                        if algo == "DFLASH"
                        else j.pop("block_size")
                    ),
                ),
            ):
                with (
                    self.subTest(algo=algo, extra=extra, mutate=mutate),
                    self.assertRaises(ValueError),
                ):
                    with self.parsed(algo, extra=extra, mutate=mutate) as a:
                        parallel_hook.handle_context_parallelism(a)
                        speculative_hook.handle_speculative_decoding(a)
            # Flag absent: native non-hybrid deployments may use other block
            # widths. Native DSA DCP itself already rejects explicit top-k >1.
            alias = (
                "--speculative-dflash-block-size"
                if algo == "DFLASH"
                else "--speculative-dspark-block-size"
            )
            with self.parsed(algo, hybrid=False, extra=[alias, "7"]) as a:
                parallel_hook.handle_context_parallelism(a)
                speculative_hook.handle_speculative_decoding(a)
                self.assertEqual(resolved_view(a).speculative_eagle_topk, 1)
                self.assertEqual(
                    resolved_view(a).speculative_num_draft_tokens,
                    7 if algo == "DFLASH" else 8,
                )


def _prefill_batch():
    seq, ext = [257, 5, 2050], [1, 2, 4]
    return NS(
        forward_mode=Mode.EXTEND,
        logical_forward_mode=Mode.EXTEND,
        capture_hidden_mode=Capture.FULL,
        eager_mixed_as_extend=False,
        seq_lens=torch.tensor(seq),
        seq_lens_cpu=torch.tensor(seq),
        seq_lens_sum=sum(seq),
        extend_seq_lens=torch.tensor(ext, dtype=torch.int32),
        extend_seq_lens_cpu=ext,
        extend_prefix_lens_cpu=[s - e for s, e in zip(seq, ext)],
        extend_num_tokens=sum(ext),
        batch_size=len(seq),
        input_ids=torch.arange(sum(ext)),
        req_pool_indices=torch.arange(len(seq)),
        global_num_tokens_cpu=None,
        attn_cp_metadata=None,
        attn_dcp_metadata=None,
        can_run_tbo=False,
        spec_info=None,
        reuse_dsa_topk_indices=False,
    )


def _layer_stack(rank, rendezvous, capture_map):
    # Import from the prerequisite patch's tests rather than duplicating its
    # device-independent DSA backend setup / Gloo GroupCoordinator adapter.
    from test_glm_dcp_prefill_interleave import Group, _backend

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        group = Group(rank)
        with get_parallel().override(
            attn_tp_size=4,
            attn_tp_rank=rank,
            attn_cp_size=1,
            attn_cp_rank=0,
            dcp_size=4,
            attn_dcp_size=4,
            attn_dcp_rank=rank,
            dcp_group=group,
            dcp_enabled=True,
            dcp_rank=rank,
        ):
            for algo, ids in capture_map.items():
                fb = _prefill_batch()
                b = _backend(
                    torch.arange(3 * 2304, dtype=torch.int32).reshape(3, -1), rank
                )
                b.dcp_external_aux = True
                with (
                    patch.object(b, "_build_topk_v2_plan", return_value=None),
                    patch.object(be, "is_cuda", return_value=False),
                ):
                    b.init_forward_metadata(fb)
                T = sum(fb.extend_seq_lens_cpu)
                assert (
                    fb.attn_dcp_metadata.dsa_external_aux_rows == T
                    and fb.attn_cp_metadata is None
                )
                # Token sequence values distinguish flattened rows with equal
                # request-local positions. Eighth row is physical padding.
                x = torch.arange(16, dtype=torch.float32).reshape(8, 2)
                pp = NS(is_first_rank=True, is_last_rank=True)
                body = glm.DeepseekV2Model.__new__(glm.DeepseekV2Model)
                torch.nn.Module.__init__(body)
                body.start_layer, body.end_layer, body.pp_group = 0, 78, pp
                body.llama_4_scaling_config, body.use_dsa, body.norm = (
                    None,
                    False,
                    torch.nn.Identity(),
                )
                body.next_full_attention_layer_id = {}
                outer = NS(model=body, pp_group=pp, lm_head=None)
                glm.DeepseekV2ForCausalLM.set_dflash_layers_to_capture(outer, ids)
                assert body.layers_to_capture == [i + 1 for i in LAYERS[algo]]
                # Use the real target layer-stack loop, capture-at-next-input
                # boundary, packer and logits FULL publication. Substitute
                # tiny per-head arithmetic for GPU projections/MLA/FFN only.
                entry = NS(
                    input_move=None,
                    input_retainable=False,
                    capture_preserves_residual=None,
                )
                boundary = NS(
                    _select=lambda h, b: (h, NS(entry=entry)),
                    _prepare=lambda h, s, *a, **kw: (s.write(h), s),
                )
                calls = []

                def layer(pos, h, batch, *args, captured_last_layer_outputs=None, **kw):
                    i = len(calls)
                    StageBoundary._prepare_attention(
                        boundary,
                        h,
                        batch.residual_stream,
                        batch,
                        capture_gathered=captured_last_layer_outputs,
                    )
                    shard = (h + rank)[:, None, :].contiguous()
                    local = heads_to_rows(shard, T, group)
                    # Check actual CP rank ownership and all head slices.
                    expected = x[rank:T:4] + i * 2.5
                    torch.testing.assert_close(
                        local, expected[:, None, :] + torch.arange(4)[None, :, None]
                    )
                    result = rows_to_heads(local + 1, T, len(h), group)[:, 0]
                    dist.all_reduce(result)
                    calls.append(i)
                    return batch.residual_stream.write(result / 4), None

                body.layers = [layer] * 78

                def logits(input_ids, hidden, lm, batch, aux):
                    value = LogitsProcessor._get_hidden_states_to_store(
                        None, hidden, None, aux, hidden, None, None, None, batch
                    )
                    return NS(hidden_states=value, hidden_states_token_indices=None)

                outer.logits_processor = logits
                with (
                    patch.object(
                        glm,
                        "get_attn_tp_context",
                        return_value=NS(maybe_input_scattered=lambda b: nullcontext()),
                    ),
                    patch.object(glm, "check_cuda_graph_backend", return_value=True),
                ):
                    result = glm.DeepseekV2ForCausalLM.forward(
                        outer, fb.input_ids, torch.arange(8), fb, input_embeds=x
                    )
                expected = torch.cat(
                    [x[:T] + (i + 1) * 2.5 for i in LAYERS[algo]], dim=-1
                )
                torch.testing.assert_close(result.hidden_states, expected)
                peers = [torch.empty_like(expected) for _ in range(4)]
                dist.all_gather(peers, result.hidden_states.contiguous())
                for other in peers:
                    torch.testing.assert_close(other, expected)
                assert (
                    len(calls) == 78
                    and attention_dcp_size(
                        backend="triton",
                        model_config=NS(attention_arch=AttentionArch.MHA),
                        dcp_size=4,
                        is_draft_worker=True,
                        is_dflash=algo == "DFLASH",
                        is_dspark=algo == "DSPARK",
                        is_hip=True,
                    )
                    == 1
                )
            assert group.transposes == 2 * 78 * 2
    finally:
        dist.destroy_process_group()


class TestExternalBridgeRuntime(unittest.TestCase):
    def test_four_rank_aux_restored_at_actual_target_layer_boundaries(self):
        from sglang.srt.model_executor.model_runner_components import (
            spec_aux_hidden_state as aux,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        # Feed the exact target capture hook list that ModelRunner derives
        # from the normalized checkpoint; do not program the tested hooks
        # with the oracle's layer IDs.
        TestExternalBridgeLaunch.setUpClass()
        capture_map = {}
        for algo in LAYERS:
            with TestExternalBridgeLaunch().parsed(algo) as args:
                parallel_hook.handle_context_parallelism(args)
                speculative_hook.handle_speculative_decoding(args)
                hf = _target()
                with (
                    patch.object(aux, "get_spec", return_value=resolved_view(args)),
                    patch.object(
                        aux,
                        "get_exec",
                        return_value=NS(features=NS(aux_hidden_state_capture=None)),
                    ),
                ):
                    conf = aux.resolve_spec_aux_hidden_state_config(
                        server_args=args,
                        model_config=NS(hf_config=hf, hf_text_config=hf),
                        spec_algorithm=SpeculativeAlgorithm.from_string(algo),
                        is_draft_worker=False,
                    )
                self.assertTrue(conf.dflash_use_aux_hidden_state)
                self.assertEqual(conf.draft_kv_num_layers, 6 if algo == "DFLASH" else 3)
                capture_map[algo] = conf.dflash_target_layer_ids
        self.assertEqual(capture_map, LAYERS)
        with tempfile.TemporaryDirectory() as td:
            mp.start_processes(
                _layer_stack,
                args=(td + "/gloo", capture_map),
                nprocs=4,
                join=True,
                start_method="fork",
            )

    def test_only_real_full_target_extend_gets_external_aux(self):
        fb = _prefill_batch()
        for mode in Mode:
            for capture in Capture:
                for target in (False, True):
                    fb.logical_forward_mode = fb.forward_mode = mode
                    fb.capture_hidden_mode = capture
                    self.assertEqual(
                        is_target_prefill(fb, target_enabled=target, external_aux=True),
                        target and mode == Mode.EXTEND and capture == Capture.FULL,
                    )
        fb = _prefill_batch()
        fb.eager_mixed_as_extend = True
        self.assertFalse(is_target_prefill(fb, target_enabled=True, external_aux=True))
        fb.eager_mixed_as_extend = False
        fb.actual_forward_mode = Mode.TARGET_VERIFY
        self.assertFalse(is_target_prefill(fb, target_enabled=True, external_aux=True))
        fb.actual_forward_mode = None
        fb.capture_hidden_mode = Capture.LAST
        self.assertTrue(
            is_target_prefill(fb, target_enabled=True)
        )  # existing native MTP unaffected

    def test_reject_incomplete_or_pruned_aux(self):
        from sglang.srt.layers.attention.dsa.dsa_dcp_interleave import (
            finish_external_prefill_aux,
        )

        for aux, idx in (
            (None, None),
            (torch.ones(2, 12), None),
            (torch.ones(7, 2), None),
            (torch.ones(7, 12), torch.arange(7)),
            (torch.ones(10, 12), None),
        ):
            with self.assertRaises(ValueError):
                finish_external_prefill_aux(
                    NS(hidden_states=aux, hidden_states_token_indices=idx),
                    live_rows=7,
                    physical_rows=8,
                    hidden_size=2,
                    layer_count=6,
                )

    def test_native_target_verify_uses_one_block_and_returns_to_dcp(self):
        from test_glm_dcp_prefill_interleave import _backend

        from sglang.srt.hf_transformers import get_config
        from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config
        from sglang.srt.speculative.draft_worker_common import (
            make_draft_block_spec_info,
        )
        from sglang.srt.speculative.dspark_components.dspark_config import (
            get_dspark_sample_from_anchor,
            resolve_runtime_config,
        )

        prefix = torch.tensor([255, 2047], dtype=torch.int32)
        reqs = torch.tensor([1, 0])
        table = (torch.arange(20).reshape(2, 10).roll(3, dims=1) + 1)[
            :, :, None
        ] * 256 + torch.arange(256)
        table = table.reshape(2, -1).int()

        def expand(ext, end, *a):
            return torch.cat(
                [
                    torch.arange(n - k + 1, n + 1, dtype=torch.int32)
                    for n, k in zip(end, ext)
                ]
            )

        for algo in LAYERS:
            TestExternalBridgeLaunch.setUpClass()
            with TestExternalBridgeLaunch().parsed(algo) as args:
                parallel_hook.handle_context_parallelism(args)
                speculative_hook.handle_speculative_decoding(args)
                resolved = resolved_view(args)
                w = resolved.speculative_num_draft_tokens
                draft = get_config(
                    resolved.speculative_draft_model_path,
                    trust_remote_code=False,
                    revision=resolved.speculative_draft_model_revision,
                )
                if algo == "DFLASH":
                    block = parse_dflash_draft_config(draft_hf_config=draft).block_size
                else:
                    runtime = resolve_runtime_config(
                        draft_hf_config=draft,
                        speculative_num_draft_tokens=w,
                        target_vocab_size=154880,
                    )
                    self.assertTrue(get_dspark_sample_from_anchor(draft))
                    self.assertEqual(runtime.verify_num_draft_tokens, w)
                    block = runtime.gamma
                spec = make_draft_block_spec_info(
                    draft_token_num=block, device=torch.device("cpu")
                )
                self.assertEqual(
                    (spec.num_tokens_per_req, spec.capture_hidden_mode, w),
                    (8, Capture.NULL, 8 if algo == "DFLASH" else 9),
                )
            slots = torch.stack([table[r, n : n + w] for r, n in zip(reqs, prefix)])
            for rank in range(4):
                b = _backend(table, rank)
                b.dcp_external_aux = True
                b.speculative_num_draft_tokens = w
                b._build_topk_v2_plan = lambda _: None
                batch = NS(
                    seq_lens=prefix,
                    seq_lens_cpu=prefix,
                    seq_lens_sum=int(prefix.sum()),
                    req_pool_indices=reqs,
                    forward_mode=Mode.DECODE,
                    out_cache_loc=slots.flatten(),
                    reqs=[],
                )
                target = NS(
                    model_runner=NS(attn_backend=b, decode_cuda_graph_runner=None)
                )

                def init(batch, runner, **kw):
                    self.assertIs(kw["capture_hidden_mode"], Capture.FULL)
                    return NS(
                        **{
                            **vars(batch),
                            "logical_forward_mode": batch.forward_mode,
                            "batch_size": 2,
                            "capture_hidden_mode": kw["capture_hidden_mode"],
                            "global_num_tokens_cpu": None,
                            "attn_cp_metadata": None,
                            "attn_dcp_metadata": DecodeContextParallelMetadata(
                                dsa_interleave_prefill=True
                            ),
                            "mark_forward_metadata_ready": lambda: None,
                        }
                    )

                emitted = []

                def verify(*, forward_batch, is_verify, batch):
                    emitted.append(forward_batch)
                    self.assertTrue(is_verify)
                    return NS(logits_output=object(), can_run_cuda_graph=False)

                target.forward_batch_generation = verify
                with (
                    get_parallel().override(
                        enable_dsa_dcp_prefill_cp=True,
                        attn_dp_enabled=False,
                        attn_cp_size=1,
                        attn_dcp_size=4,
                        attn_dcp_rank=rank,
                    ),
                    patch(
                        "sglang.srt.speculative.dflash_info.ForwardBatch.init_new",
                        side_effect=init,
                    ),
                    patch(
                        "sglang.srt.speculative.spec_utils.prepare_mamba_track_for_verify"
                    ),
                    patch.object(be, "is_cuda", return_value=False),
                    patch.object(be, "seqlens_expand_triton", expand),
                ):
                    positions = prefix[:, None] + torch.arange(w)
                    if algo == "DFLASH":
                        spec = DFlashVerifyInput(
                            draft_token=torch.arange(2 * w),
                            positions=positions.flatten(),
                            draft_token_num=w,
                        )
                        worker = NS(target_worker=target)
                        f, _ = df.DFlashWorkerV2._prepare_static_target_verify(
                            worker, batch, NS(nxt_kv_lens_cpu=None), spec
                        )
                    else:
                        worker = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
                        (
                            worker.target_worker,
                            worker._target_is_dsv41,
                            worker.verify_num_draft_tokens,
                        ) = target, False, w
                        worker._verify_backend_self_adds_seq_lens_cache = None
                        worker.run_non_compact(
                            batch=batch,
                            draft_input=NS(nxt_kv_lens_cpu=None),
                            verify_ids_2d=torch.arange(2 * w).reshape(2, w),
                            verify_window=NS(
                                positions_2d=positions,
                                verify_cache_loc=slots.flatten(),
                                iteration_ids=None,
                            ),
                        )
                        f = emitted[0]
                self.assertIs(batch.seq_lens_cpu, prefix)
                self.assertEqual(f.forward_mode, Mode.TARGET_VERIFY)
                self.assertEqual(f.spec_info.num_tokens_per_req, w)
                self.assertIsNone(f.attn_dcp_metadata)
                m = b.forward_metadata
                self.assertIsNone(m.dcp_interleave)
                self.assertFalse(m.dcp_gathered_prefill)
                self.assertEqual(
                    m.max_seq_len_k, int(prefix.max()) + w
                )  # not prefix + 2*w
                self.assertEqual(
                    tuple(m.page_table_1.shape), (2 * w, int(prefix.max()) + w)
                )
                torch.testing.assert_close(
                    m.dsa_seqlens_expanded, (positions + 1).flatten().int()
                )
                torch.testing.assert_close(
                    m.page_table_1,
                    table[reqs, : int(prefix.max()) + w].repeat_interleave(w, 0),
                )
                self.assertEqual(b.get_indexer_metadata(0, f).dcp_size, 4)

    def test_mirrorless_dflash_and_restore_on_native_failure(self):
        w = 8
        b = NS(seq_lens_cpu=None, seq_lens_sum=11)
        next_lens = torch.tensor([15, 12])
        draft = NS(nxt_kv_lens_cpu=next_lens, nxt_kv_lens_sum=27)
        target = object()
        for hybrid in (False, True):

            def plan(batch, actual_target, *, defer_metadata_init):
                self.assertIs(actual_target, target)
                self.assertIs(batch.seq_lens_cpu, None if hybrid else next_lens)
                self.assertEqual(batch.seq_lens_sum, 11 if hybrid else 27)
                raise RuntimeError("planning failed")

            spec = NS(draft_token_num=w, prepare_for_verify=plan)
            with get_parallel().override(
                enable_dsa_dcp_prefill_cp=hybrid, attn_dp_enabled=False
            ):
                with self.assertRaisesRegex(RuntimeError, "planning failed"):
                    df.DFlashWorkerV2._prepare_static_target_verify(
                        NS(target_worker=target), b, draft, spec
                    )
            self.assertIsNone(b.seq_lens_cpu)
            self.assertEqual(b.seq_lens_sum, 11)

    def test_commit_only_accepted_widened_slots_via_both_worker_paths(self):
        # A rank's draft owns its own heads at *every* committed slot. Check
        # both physical layouts at a page boundary with 0/partial/full acceptance.
        for algo in LAYERS:
            w = 8 if algo == "DFLASH" else 9
            bs = 3
            pos = torch.tensor([255, 2047, 513])[:, None] + torch.arange(w)
            ids = torch.tensor([1024, 256, 2304])[:, None] + torch.arange(w)
            lengths = torch.tensor([0, 2, w], dtype=torch.int32)
            buf = torch.full((2700, 1, 1), -1, dtype=torch.int64)
            hidden = torch.arange(bs * w + 1).reshape(-1, 1)  # one physical padding row
            pool = NS(k_buffer=[buf])

            def projected(k):
                return k.reshape(-1, 1, 1)

            pool.set_kv_buffer = lambda layer, loc, k, v, *a, **kw: buf.index_copy_(
                0, loc.loc, k
            )

            def store(layer, loc, commit, k, v, *args):
                torch.testing.assert_close(loc.loc, ids)
                mem._set_mha_kv_buffer_prefix_valid(pool, layer, loc.loc, commit, k, v)

            pool.layer_router = NS(layer=lambda _: NS(store_prefix=store))
            with patch.multiple(mem, _is_hip=False, _is_cuda=False):
                if algo == "DFLASH":
                    attn = NS(
                        kv_proj_only=lambda x: (x, x),
                        apply_k_norm=lambda k: k,
                        apply_k_rope=lambda p, k: k,
                        num_kv_heads=1,
                        head_dim=1,
                        attn=NS(layer_id=0, k_scale=None, v_scale=None),
                    )
                    worker = NS(
                        block_size=w,
                        model_runner=NS(device=torch.device("cpu")),
                        draft_model_runner=NS(token_to_kv_pool=pool),
                        draft_parallel_layout=NS(tp_group=None),
                        lilicorr=None,
                        _use_fused_kv_materialize=False,
                        draft_model=NS(
                            project_target_hidden=lambda x: x,
                            layers=[NS(self_attn=attn)],
                            prepare_context_hidden_for_kv=lambda l, h: h,
                        ),
                    )
                    run = df.DFlashWorkerV2._append_target_hidden_to_draft_kv_by_loc.__wrapped__
                    kwargs = dict(
                        cache_loc=ids.flatten(),
                        positions=pos.flatten(),
                        cache_loc_2d=ids,
                        commit_lens=lengths,
                    )
                    with patch.object(df, "is_gfx95_supported", return_value=False):
                        run(worker, target_hidden=hidden, **kwargs)
                        with self.assertRaises(ValueError):
                            run(worker, target_hidden=hidden[:0], **kwargs)
                        with self.assertRaises(ValueError):
                            run(
                                worker,
                                target_hidden=hidden,
                                **{**kwargs, "cache_loc_2d": ids.view(1, -1)},
                            )
                else:

                    def write(
                        *,
                        target_hidden,
                        pool,
                        positions,
                        cache_loc,
                        cache_loc_2d,
                        commit_lens,
                        **kw,
                    ):
                        torch.testing.assert_close(positions, pos.flatten())
                        torch.testing.assert_close(cache_loc, ids.flatten())
                        store(
                            NS(layer_id=0),
                            mem.KVWriteLoc(cache_loc_2d, physical=True),
                            commit_lens,
                            projected(target_hidden),
                            projected(target_hidden),
                        )

                    inject = TargetHiddenKvInjector.__new__(TargetHiddenKvInjector)
                    inject.model_runner = NS(device="cpu")
                    inject.draft_model = NS(write_target_hidden_kv=write)
                    inject.draft_model_runner = NS(
                        runner_ids=object(), token_to_kv_pool=pool
                    )
                    plan = NS(
                        write_ids=lambda runner, kind=None, cols=None: (
                            None
                            if kind == mem.IdSpaceKind.SLIDING_WINDOW
                            else ids.flatten()
                        )
                    )
                    obj = NS(kv_injector=inject, verify_num_draft_tokens=w)
                    kwargs = dict(
                        batch=None,
                        layout=None,
                        hidden_strided=None,
                        bs=bs,
                        run_compact=False,
                        verify_window=NS(
                            iteration_ids=plan,
                            verify_cache_loc_2d=ids,
                            positions_2d=pos,
                        ),
                        commit_lens=lengths,
                    )
                    TargetVerifyExecutor.commit_hidden(
                        obj, logits_output=NS(hidden_states=hidden), **kwargs
                    )
                    # Mathematically reshapeable [bs*8,9] into [bs,9,8] but not valid rows!
                    with self.assertRaises(ValueError):
                        TargetVerifyExecutor.commit_hidden(
                            obj,
                            logits_output=NS(hidden_states=torch.ones(bs * 8, 9)),
                            **kwargs,
                        )
            expected = torch.full_like(buf, -1)
            for i, n in enumerate(lengths):
                expected[ids[i, :n]] = projected(hidden[i * w : i * w + n])
            torch.testing.assert_close(buf, expected)


if __name__ == "__main__":
    unittest.main()
