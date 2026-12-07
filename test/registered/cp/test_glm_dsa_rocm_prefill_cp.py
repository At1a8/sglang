"""CPU contracts for gfx950 GLM DSA: only the device kernels/collective are mocked."""

import unittest
from contextlib import contextmanager, nullcontext
from itertools import accumulate
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import model_hook, parallel_hook
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.environ import envs
from sglang.srt.layers import radix_attention
from sglang.srt.layers.attention import dsa_backend as backend
from sglang.srt.layers.attention.dsa import dsa_indexer as indexer
from sglang.srt.layers.attention.dsa import utils
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.cp import base, interleave
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mla_rocm as mla,
)
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _batch():
    # Three requests, including a prefix. Rank 1 has no query for request 0.
    # Model positions are local; batch slots/sequence lengths are global.
    return NS(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.arange(5),
        attn_cp_metadata=interleave.InterleaveContextParallelMetadata(
            total_seq_lens=5,
            bs=3,
            per_rank_logical_token=[3, 2],
            per_rank_actual_token=[4, 4],
            max_rank_len=[4, 4],
        ),
        extend_seq_lens_cpu=[1, 1, 3],
        extend_seq_lens=torch.tensor([1, 1, 3], dtype=torch.int32),
        extend_prefix_lens_cpu=[3, 4, 5],
        seq_lens=torch.tensor([4, 5, 8], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([4, 5, 8], dtype=torch.int32),
        req_pool_indices=torch.arange(3),
        batch_size=3,
        seq_lens_sum=17,
        global_num_tokens_cpu=None,
        global_num_token_non_padded_cpu=None,
        # A graph bucket can retain slots after the five live ones.
        out_cache_loc=torch.tensor([9, 2, 17, 7, 5, 29, 30, 31]),
        out_cache_loc_is_physical=True,
    )


@contextmanager
def _cp(rank, global_rows):
    """Supply the other rank's contribution, and check this rank actually sent its own."""
    strategy = interleave.InterleaveCPStrategy(cp_size=2)

    def gather(out, sent):
        shards = []
        for r in range(2):
            part = global_rows[r::2].contiguous()
            if sent.dtype == torch.uint8:
                part = part.view(torch.uint8)
            part = part.reshape(-1, *sent.shape[1:])
            padded = torch.zeros_like(sent)
            padded[: part.shape[0]] = part
            shards.append(padded)
        torch.testing.assert_close(sent, shards[rank])
        torch.cat(shards, out=out)

    with (
        patch.object(base, "_STRATEGY", strategy),
        get_parallel().override(
            attn_cp_rank=rank, attn_cp_size=2, attn_cp_group=object()
        ),
        patch.object(interleave, "is_allocation_symmetric", return_value=False),
        patch.object(interleave, "use_symmetric_memory", return_value=nullcontext()),
        patch.object(interleave, "attn_cp_all_gather_into_tensor", side_effect=gather),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        yield strategy


class TestGLMDSARocmCP(unittest.TestCase):
    def test_launch_and_worker_gate_agree(self):
        for arch, gfx, strategy, prefill, ok in (
            ("GlmMoeDsaForCausalLM", "gfx950", "interleave", "triton", True),
            ("GlmMoeDsaForCausalLM", "gfx950", "interleave", "tilelang", True),
            ("GlmMoeDsaForCausalLM", "gfx951", "interleave", "triton", False),
            ("GlmMoeDsaForCausalLM", "gfx950", "zigzag", "triton", False),
            ("GlmMoeDsaForCausalLM", "gfx950", "interleave", "aiter", False),
            (
                "Glm5NextForConditionalGeneration",
                "gfx950",
                "interleave",
                "triton",
                False,
            ),
            ("GlmMoeDsaForCausalLMNextN", "gfx950", "interleave", "triton", False),
            ("DeepseekV32ForCausalLM", "gfx950", "interleave", "triton", False),
            ("DeepseekV4ForCausalLM", "gfx942", "interleave", "triton", True),
        ):
            cfg = NS(
                model_path="/local",
                enable_prefill_cp=True,
                attn_cp_size=2,
                cp_strategy=strategy,
                attention_backend="dsa",
                dsa_prefill_backend=prefill,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                cp_kv_layout=None,
                enable_kv_cache_sharding=False,
                enable_dsa_cache_layer_split=False,
                enable_unified_memory=False,
                tp_size=2,
                attn_dp_size=1,
                moe_dp_size=1,
                enable_aiter_allreduce_fusion=False,
            )
            hf = NS(architectures=[arch], model_type="glm_moe_dsa", index_topk=2048)
            model = NS(hf_config=hf, hf_text_config=hf)
            with (
                self.subTest(arch=arch, gfx=gfx, strategy=strategy, prefill=prefill),
                override_platform(is_hip=True, is_musa=False),
                patch(
                    "sglang.kernels.arch.current_arch",
                    return_value=NS(hip=NS(gcn_arch=gfx)),
                ),
                patch.object(parallel_hook, "model_config_of", return_value=model),
                patch.object(parallel_hook, "resolve_cp_tp_group_sharing"),
                patch.object(utils, "process_model_config", return_value=model),
                patch.object(utils, "get_parallel", return_value=cfg),
                patch.object(utils, "get_exec", return_value=NS(kernel=cfg)),
                patch.object(utils, "is_hip", return_value=True),
                patch.object(base, "_STRATEGY", None),
            ):
                if ok:
                    parallel_hook.handle_context_parallelism(cfg)
                else:
                    with self.assertRaisesRegex(ValueError, "Prefill CP on HIP"):
                        parallel_hook.handle_context_parallelism(cfg)
                self.assertEqual(utils.is_dsa_enable_prefill_cp(), ok)

    def test_cp_does_not_inject_incompatible_glm_allreduce_default(self):
        hf = NS(architectures=["GlmMoeDsaForCausalLM"], index_topk=2048)
        for enabled in (False, True):
            args = NS(
                model_path="/local",
                nnodes=1,
                tp_size=2,
                attn_dp_size=1,
                attn_cp_size=2 if enabled else 1,
                enable_prefill_cp=enabled,
                enable_deterministic_inference=False,
                enable_two_batch_overlap=False,
                enable_dsa_cache_layer_split=False,
                enable_cp_decode_attn_tp=False,
                enable_aiter_allreduce_fusion=False,
                disaggregation_mode="null",
                ep_join_mode=None,
                cuda_graph_config=CudaGraphConfig(),
            )
            with (
                self.subTest(cp=enabled),
                override_platform(is_hip=True, is_xpu=False, is_npu=False),
                patch.multiple(
                    model_hook,
                    model_config_of=lambda _: NS(hf_config=hf, decision_config=None),
                    collect_model_override_declarations=lambda *args: [],
                    get_linear_attn_spec=lambda _: None,
                    run_post_process_pass=Mock(),
                    handle_mamba_radix_cache=Mock(),
                ),
                envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(2048),
                envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            ):
                model_hook.handle_model_specific_adjustments(args)
                self.assertEqual(
                    resolved_view(args).enable_aiter_allreduce_fusion, not enabled
                )

    def test_indexer_short_long_and_chunked_use_only_logical_rows(self):
        # All three go through Indexer.forward_cuda (also the HIP entry).
        # Mock GPU GEMMs/top-k/TP transport; keep real metadata, RoPE routing,
        # K gather/unshuffle, FP8 writer dispatch, and chunk/result assignment.
        for long, chunk in ((False, False), (True, False), (True, True)):
            fb = _batch()
            if long:
                fb.seq_lens = fb.seq_lens_cpu = torch.tensor(
                    [4, 2049, 2053], dtype=torch.int32
                )
                fb.extend_prefix_lens_cpu = [3, 2048, 2050]
            ix = indexer.Indexer.__new__(indexer.Indexer)
            torch.nn.Module.__init__(ix)
            ix.index_topk, ix.head_dim, ix.rope_head_dim, ix.block_size = (
                2048,
                2,
                1,
                128,
            )
            ix.num_init_tokens = ix.num_local_tokens = 0
            ix.dsa_enable_prefill_cp = True
            ix.use_dsa_indexer_fusion = ix.use_gfx950_fused_indexer = False
            ix.skip_rope = ix.apply_hadamard = ix.use_aiter_fused_fp8_writer = False
            ix.use_prefill_lite_topk = ix.logits_with_pp_recv = False
            ix.alt_stream = ix._wk_gate_weight = ix.tp_split_min_rows = None
            ix.scale_fmt = "ue8m0"
            ix.wk = ix.wq_b = lambda t: (t.clone(), None)
            ix.weights_proj = ix.k_norm = lambda t: t
            ix.rotary_emb = lambda p, q, k: (
                q + p.reshape((-1,) + (1,) * (q.ndim - 1)),
                k + p.reshape((-1,) + (1,) * (k.ndim - 1)),
            )

            # Only the ragged scorer's device-index assertion needs this facade.
            class IndexedCPU:
                device = torch.device("cpu", 0)

                def __init__(self, tensor):
                    self.tensor, self.shape = tensor, tensor.shape

                def __getitem__(self, key):
                    return self.tensor[key]

            ix._quantize_query = lambda q, _: (IndexedCPU(q), torch.ones(q.shape[:2]))
            ix._get_logits_head_gate = lambda x, s: s.unsqueeze(-1)
            be = backend.DeepseekSparseAttnBackend.__new__(
                backend.DeepseekSparseAttnBackend
            )
            be.device = "cpu"
            be._kv_shard_pool = be.runner_ids = be.hisparse_coordinator = None
            be.real_page_span = be.physical_page_size = be.dsa_index_kpool = (
                be.attn_dcp_size
            ) = 1
            be.dsa_index_topk = 2048
            be.dsa_shards_index_k = be.dsa_kv_cache_store_fp8 = be.dsa_fp4_index_k = (
                be.use_mha
            ) = False
            be.use_fused_topk = True
            be.dsa_packed_extend_topk = False
            be.dsa_prefill_impl = "triton"
            be.max_kv_len = 2053
            be.set_dsa_prefill_impl = lambda fb: None
            be._arange_buf = torch.arange(16, dtype=torch.int32)
            be.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
            table = (
                torch.arange(3 * be.max_kv_len, dtype=torch.int32).reshape(3, -1) + 32
            )
            be.req_to_token_pool = NS(req_to_token=table)
            pool = NS(
                index_page_size=1,
                get_index_k_with_scale_buffer=lambda **kw: torch.empty(
                    (32, 132), dtype=torch.uint8
                ),
                get_index_k_scale_buffer=lambda layer, lens, tables, n, maxlen: (
                    torch.zeros(n, 2, dtype=torch.uint8),
                    torch.ones(n, dtype=torch.float32),
                ),
            )
            # Each key has a distinct latent and a position-sensitive first column.
            positions = torch.cat(
                [
                    torch.arange(n - e, n)
                    for n, e in zip(fb.seq_lens.tolist(), fb.extend_seq_lens_cpu)
                ]
            )
            x = torch.arange(10, dtype=torch.float32).reshape(5, 2)
            expected = x.clone()
            expected[:, 0] += positions

            def split_counts(lens, nonempty, size, rank):
                counts = [
                    sum(i % size == rank for i in range(end - n, end))
                    for n, end in zip(lens.tolist(), accumulate(lens.tolist()))
                ]
                selected = [i for i, n in enumerate(counts) if n]
                self.assertEqual(nonempty, len(selected))
                return lens.new_tensor([counts[i] for i in selected]), lens.new_tensor(
                    selected
                )

            def topk(score, lengths, page_table_size_1, cu_seqlens_q, topk, row_starts):
                req = torch.arange(len(cu_seqlens_q) - 1).repeat_interleave(
                    cu_seqlens_q.diff()
                )
                self.assertEqual(len(req), score.shape[0])
                self.assertEqual(len(lengths), score.shape[0])
                result = torch.full((len(lengths), topk), -1, dtype=torch.int32)
                for r, n in enumerate(lengths.tolist()):
                    if n <= topk:
                        picked = torch.arange(n)
                    else:
                        start = int(row_starts[r])
                        picked = score[r, start : start + n].topk(topk).indices
                    result[r, : len(picked)] = page_table_size_1[req[r], picked]
                return result

            def scores(_, q, w, kv, ks, ke, *args, **kwargs):
                self.assertEqual(len(q), len(w))
                self.assertEqual(len(q), len(ks))
                self.assertEqual(len(q), len(ke))
                return torch.arange(len(kv[0]), dtype=torch.float32).repeat(len(q), 1)

            with (
                self.subTest(long=long, chunk=chunk),
                _cp(1, expected) as cp,
                patch.object(utils, "is_dsa_prefill_cp_interleave", return_value=True),
                patch(
                    "sglang.kernels.ops.attention.dsa.cp_split.dsa_cp_interleave_q_seqs",
                    split_counts,
                ),
                patch.multiple(
                    indexer,
                    get_attn_backend=lambda: be,
                    get_token_to_kv_pool=lambda: pool,
                    _is_hip=True,
                    _is_cuda=False,
                    _is_gfx95_supported=True,
                    _use_aiter=True,
                    _use_aiter_preshuffle=False,
                    _index_k_dcp=lambda: (1, 0),
                    dsa_shards_index_k=lambda: False,
                    mqa_logits_should_chunk=lambda **kw: (chunk, 1),
                    maybe_capture_indexer_topk=lambda i, x: x,
                ),
                patch.object(
                    indexer, "indexer_k_quant_and_cache", create=True
                ) as store,
                patch.object(
                    indexer,
                    "dsa_indexer_hip",
                    NS(ragged_mqa_logits=Mock(side_effect=scores)),
                    create=True,
                ),
                patch.dict(
                    "sys.modules",
                    {
                        "sglang.kernels.ops.quantization.act_quant_tilelang": NS(
                            act_quant=None
                        ),
                        "sgl_kernel": NS(
                            fast_topk_transform_fused=topk,
                            fast_topk_transform_ragged_fused=None,
                        ),
                    },
                ),
                envs.SGLANG_OPT_USE_TOPK_V2.override(False),
                envs.SGLANG_DSA_FUSE_TOPK.override(True),
            ):
                be.init_forward_metadata(fb)
                md = be.forward_metadata
                lengths = [int(fb.seq_lens[1]), int(fb.seq_lens[2]) - 1]
                self.assertEqual(md.dsa_seqlens_expanded.tolist(), lengths)
                self.assertEqual(
                    md.dsa_cache_seqlens_int32.tolist(),
                    [min(n, 2048) for n in lengths] + [0, 0],
                )
                self.assertEqual(
                    md.indexer_k_start_end[0].tolist(), [0, int(fb.seq_lens[1])]
                )
                self.assertEqual(md.token_to_batch_idx.tolist(), [0, 1])
                local, pos = (
                    cp.shard_hidden_states(x, fb),
                    cp.shard_position_ids(positions, fb),
                )
                result = ix.forward_cuda(local, local, pos, fb, 0, use_cuda_graph=False)
                self.assertEqual(
                    indexer.dsa_indexer_hip.ragged_mqa_logits.call_count,
                    (2 if chunk else 1) if long else 0,
                )
                store.assert_called_once()
                torch.testing.assert_close(store.call_args.args[0], expected)
                torch.testing.assert_close(
                    store.call_args.args[2], fb.out_cache_loc[:5]
                )
                self.assertEqual(result.shape, (4, 2048))
                self.assertTrue(result[2:].eq(-1).all())
                for r, n in enumerate(lengths):
                    values = result[r][result[r] >= 0].sort().values
                    torch.testing.assert_close(
                        values, table[r + 1, max(n - 2048, 0) : n]
                    )
                if not long:
                    static = torch.full_like(result, 999)
                    ix._forward_cuda_k_only(
                        local,
                        pos,
                        fb,
                        0,
                        None,
                        be.get_indexer_metadata(0, fb),
                        topk_result=static,
                    )
                    torch.testing.assert_close(static, result)

    def test_mla_local_rope_and_single_replicated_write(self):
        fb = _batch()
        positions = torch.tensor([3, 4, 5, 6, 7])
        latent = torch.arange(5 * 3, dtype=torch.bfloat16).reshape(5, 1, 3)
        k_scale = torch.tensor(2.0)
        reference = latent.clone()
        reference[..., -1] += positions[:, None]
        for rank in (0, 1):
            for dtype in (torch.float8_e4m3fn, torch.bfloat16):
                expected = (reference.float() / k_scale).to(dtype)
                cache = torch.full((32, 1, 3), -1.0, dtype=torch.float32)
                writer = Mock()

                def store(layer, loc, k, rope):
                    self.assertTrue(loc.physical)
                    torch.testing.assert_close(loc.loc, fb.out_cache_loc[:5])
                    self.assertEqual(k.dtype, dtype)
                    cache[loc.loc] = torch.cat((k, rope), -1).float()

                writer.store_mla.side_effect = store
                be = backend.DeepseekSparseAttnBackend.__new__(
                    backend.DeepseekSparseAttnBackend
                )
                be.dsa_prefill_impl = be.dsa_decode_impl = "triton"
                be.dsa_shards_index_k = be.dsa_kv_cache_store_fp8 = be.use_mha = False
                be.dsa_index_kpool = be.attn_dcp_size = 1
                be.use_fused_topk = True
                be.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
                be.hisparse_coordinator = None
                be.token_to_kv_pool = NS(
                    layer_router=NS(
                        layer=lambda _: writer, read=lambda _: NS(key=lambda: cache)
                    )
                )
                be.forward_metadata = NS(max_seq_len_k=8, dcp_gathered_prefill=False)
                layer = radix_attention.RadixAttention(1, 3, 1.0, 1, 0, v_head_dim=2)
                layer.k_scale = k_scale
                attn = NS(
                    current_attention_backend="dsa",
                    attn_mqa=layer,
                    rotary_emb=NS(cos_cache=None, sin_cache=None, is_neox_style=False),
                    _skip_rope_for_dsa_tilelang_fused=lambda: True,
                    kv_cache_dtype="fp8_e4m3"
                    if dtype == torch.float8_e4m3fn
                    else "bfloat16",
                    num_local_heads=1,
                    kv_lora_rank=2,
                    qk_rope_head_dim=1,
                    is_dcp_mla_decode_phase=lambda _: False,
                    use_deep_gemm_bmm=False,
                    o_proj=lambda x: (x, None),
                    next_skip_topk=None,
                )

                def fused(
                    qn,
                    qr,
                    kn,
                    kr,
                    staging,
                    slots,
                    pos,
                    cos,
                    sin,
                    scale,
                    neox,
                    *,
                    q_out_dtype,
                ):
                    torch.testing.assert_close(slots, torch.arange(4))
                    self.assertIs(scale, k_scale)
                    self.assertEqual(staging.shape, (4, 1, 3))
                    self.assertEqual(staging.dtype, dtype)
                    self.assertEqual(q_out_dtype, dtype)
                    rotated = kr + pos[:, None, None]
                    staging.copy_(
                        (torch.cat((kn, rotated), -1).float() / scale).to(dtype)
                    )
                    q = torch.cat((qn, qr + pos[:, None, None]), -1).to(q_out_dtype)
                    return q, None, rotated, None  # separate rope output is unscaled

                topk = torch.zeros(4, 2, dtype=torch.int32)
                with (
                    self.subTest(rank=rank, dtype=dtype),
                    _cp(rank, expected) as cp,
                    patch.object(backend, "_is_hip", True),
                    patch.object(
                        mla, "get_token_to_kv_pool", return_value=NS(dtype=dtype)
                    ),
                    patch.object(
                        mla, "fused_qk_rope_cat_and_cache_mla", fused, create=True
                    ),
                    patch.object(mla, "rocm_absorb_v_bmm", side_effect=lambda a, x: x),
                    patch.object(radix_attention, "get_attn_backend", return_value=be),
                    patch(
                        "sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd"
                    ) as sparse,
                ):
                    local = cp.shard_hidden_states(latent, fb)
                    pos = cp.shard_position_ids(positions, fb)
                    kn, kr = local.split((2, 1), dim=-1)
                    sparse.side_effect = lambda **kw: kw["q_nope"].float().unsqueeze(0)
                    mla.DeepseekMLARocmForwardMixin.forward_absorb_rocm_core(
                        attn, kr, kr, kn, kn, fb, None, pos, topk, None
                    )
                    writer.store_mla.assert_called_once()
                    q = sparse.call_args.kwargs
                    torch.testing.assert_close(
                        q["q_nope"].float(), kn.to(dtype).float()
                    )
                    torch.testing.assert_close(
                        q["q_rope"].float(), (kr + pos[:, None, None]).to(dtype).float()
                    )
                    want_cache = torch.full_like(cache, -1.0)
                    want_cache[fb.out_cache_loc[:5]] = expected.float()
                    torch.testing.assert_close(cache, want_cache)

    def test_unsharded_prefill_and_verify_keep_the_fused_writer(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY):
            fb = _batch()
            fb.forward_mode = mode
            if mode == ForwardMode.EXTEND:
                fb.attn_cp_metadata = None
            q = torch.ones(3, 1, 3)
            mqa = Mock(return_value=torch.ones(3, 1, 2))
            attn = NS(
                current_attention_backend="dsa",
                attn_mqa=mqa,
                rotary_emb=object(),
                _skip_rope_for_dsa_tilelang_fused=lambda: True,
                kv_lora_rank=2,
                num_local_heads=1,
                is_dcp_mla_decode_phase=lambda _: False,
                use_deep_gemm_bmm=False,
                o_proj=lambda x: (x, None),
                next_skip_topk=None,
            )
            with (
                self.subTest(mode=mode),
                patch.object(
                    mla,
                    "_fused_rope_cat_and_cache",
                    return_value=(q, None, q[..., 2:], None),
                ) as fused,
                patch.object(mla, "rocm_absorb_v_bmm", side_effect=lambda a, x: x),
            ):
                mla.DeepseekMLARocmForwardMixin.forward_absorb_rocm_core(
                    attn,
                    q[..., 2:],
                    q[..., 2:],
                    q[..., :2],
                    q[..., :2],
                    fb,
                    None,
                    None,
                    None,
                    None,
                )
                self.assertIs(fused.call_args.args[-1], fb.out_cache_loc)
                self.assertIsNone(fused.call_args.kwargs["local_kv"])
                self.assertFalse(mqa.call_args.kwargs["save_kv_cache"])
                self.assertIsNone(mqa.call_args.args[1])
                self.assertEqual(
                    mqa.call_args.kwargs["q_rope"] is None,
                    mode == ForwardMode.TARGET_VERIFY,
                )


if __name__ == "__main__":
    unittest.main()
