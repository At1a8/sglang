"""GLM/gfx950 DSA interleave + native DCP: real 4-rank CPU collectives."""

import tempfile
import unittest
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.arg_groups import parallel_hook
from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend as be
from sglang.srt.layers.attention.dsa import dsa_indexer as ix
from sglang.srt.layers.attention.dsa.dsa_dcp_interleave import (
    DsaDcpInterleavePlan,
    heads_to_rows,
    is_target_prefill,
    rows_to_heads,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.dcp.metadata import DecodeContextParallelMetadata
from sglang.srt.mem_cache import memory_pool as mem
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mla as mla,
)
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class Group:
    world_size = 4

    def __init__(self, rank):
        self.rank_in_group = rank
        self.transposes = self.gathers = 0

    def all_to_all_single(self, out, sent):
        self.transposes += 1
        dist.all_to_all_single(out, sent)

    def all_gather_into_tensor(self, out, sent):
        self.gathers += 1
        # Native DCP's top-k gather is in-place; make its local send explicit for Gloo.
        dist.all_gather_into_tensor(out, sent.contiguous().clone())


def _sparse(*, q_nope, q_rope, kv, indices, sm_scale, d_v):
    q = torch.cat((q_nope, q_rope), -1).float()
    idx = indices[:, 0]
    gathered = kv.float()[:, 0][idx.clamp_min(0).long()]
    logits = torch.einsum("thd,tkd->thk", q, gathered) * sm_scale
    probs = logits.masked_fill(idx[:, None] < 0, -torch.inf).softmax(-1)
    return torch.einsum("thk,tkd->thd", probs, gathered[:, :, :d_v]).bfloat16()[None]


def _backend(table, rank):
    b = be.DeepseekSparseAttnBackend.__new__(be.DeepseekSparseAttnBackend)
    b.attn_dcp_size, b.attn_dcp_rank, b.dcp_prefill_cp4 = 4, rank, True
    b.req_to_token_pool = NS(req_to_token=table)
    b.device, b.max_kv_len = "cpu", table.shape[1]
    b.real_page_span = b.physical_page_size = 64
    b.dsa_index_kpool, b.dsa_index_topk = 1, 4
    b.dsa_shards_index_k = b.dsa_fp4_index_k = b.dsa_kv_cache_store_fp8 = b.use_mha = (
        False
    )
    b._kv_shard_pool = b.runner_ids = b.hisparse_coordinator = None
    b._arange_buf = torch.arange(64, dtype=torch.int32)
    b.dsa_prefill_impl = b.dsa_decode_impl = "triton"
    b.set_dsa_prefill_impl = lambda fb: None
    b.use_fused_topk = b.dsa_packed_extend_topk = True
    b.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
    return b


def _worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        _check_worker(rank, Group(rank))
    finally:
        dist.destroy_process_group()


def _check_worker(rank, group):
    # More than 2048 history rows; a partial page, shared/non-monotone pages,
    # uneven prefixes, one-row requests with no query on most ranks.
    seq, ext = [2061, 75, 3, 259], [6, 1, 1, 3]
    pages = [[17, 3, 15, 12, 16, 5, 21, 6, 9], [17], [7], [16, 8]]
    table = torch.zeros(len(seq), max(seq), dtype=torch.int32)
    for i, ids in enumerate(pages):
        slots = (torch.tensor(ids)[:, None] * 256 + torch.arange(256)).flatten()
        table[i, : seq[i]] = slots[: seq[i]]
    # A history fragmented at the indexer's (64-slot) page boundary: do
    # not reconstruct all 256 widened slots from the request's first page.
    table[1, 64:75] = 20 * 256 + torch.arange(64, 75)
    n = sum(ext)
    fb = NS(
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        eager_mixed_as_extend=False,
        seq_lens=torch.tensor(seq),
        seq_lens_cpu=torch.tensor(seq),
        seq_lens_sum=sum(seq),
        extend_seq_lens=torch.tensor(ext, dtype=torch.int32),
        extend_seq_lens_cpu=ext,
        extend_prefix_lens_cpu=[s - e for s, e in zip(seq, ext)],
        extend_num_tokens=n,
        batch_size=len(seq),
        input_ids=torch.arange(n),
        req_pool_indices=torch.arange(len(seq)),
        global_num_tokens_cpu=None,
        attn_cp_metadata=None,
        attn_dcp_metadata=None,
        out_cache_loc_is_physical=False,
        out_cache_loc=torch.cat(
            [table[i, s - e : s] for i, (s, e) in enumerate(zip(seq, ext))]
        ),
    )
    b = _backend(table, rank)
    # Only device ops are replaced. Run the real DSA metadata/dispatch and indexer loop.
    with (
        get_parallel().override(
            attn_tp_size=4,
            attn_tp_rank=rank,
            attn_dcp_size=4,
            attn_dcp_rank=rank,
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_dp_size=1,
            dcp_size=4,
            dcp_enabled=True,
            dcp_rank=rank,
            dcp_group=group,
        ),
        patch.object(be, "_is_hip", True),
        patch.object(be, "is_cuda", return_value=False),
        patch.object(b, "_build_topk_v2_plan", return_value=None),
        patch.object(
            b, "_plan_dcp_gathered_prefill", side_effect=AssertionError("native plan")
        ),
    ):
        b.init_forward_metadata(fb)
        md = b.forward_metadata
        assert md.dcp_interleave.live == n and not md.dcp_gathered_prefill
        assert fb.attn_dcp_metadata.dsa_interleave_prefill
        assert (
            fb.attn_dcp_metadata.dcp_kv_buffer is None and fb.attn_cp_metadata is None
        )
        # Exercise grouping scratch boundaries without a large test allocation.
        object.__setattr__(
            md,
            "dcp_interleave",
            DsaDcpInterleavePlan.build(table, seq, ext, 64, 4, budget=256),
        )
        idx_md = b.get_indexer_metadata(0, fb)
        assert not idx_md.force_unfused_topk and idx_md.dcp_size == 4
        indexer = ix.Indexer.__new__(ix.Indexer)
        torch.nn.Module.__init__(indexer)
        indexer.index_topk, indexer.num_init_tokens, indexer.num_local_tokens = 4, 0, 0
        indexer.fp4_index_k = indexer.use_prefill_lite_topk = False
        indexer._with_real_sm_count = nullcontext
        keys = NS(
            index_page_size=64,
            get_index_k_scale_buffer=lambda *a: (
                torch.zeros((sum(seq), 2), dtype=torch.uint8),
                torch.ones(sum(seq)),
            ),
        )

        # The real HIP indexer verifies an indexed device; tensors stay on CPU.
        class Indexed:
            device = torch.device("cpu", 0)
            data = torch.arange(n + 1, dtype=torch.float32).reshape(-1, 1, 1)
            shape = data.shape

            def __getitem__(self, k):
                return self.data[k]

        seen = []

        def score(_, q, w, kv, ks, ke, *args, **kwargs):
            ids = q.flatten().long()
            torch.testing.assert_close(w.flatten(), ids.float())
            torch.testing.assert_close(ks, md.indexer_k_start_end[0][ids])
            torch.testing.assert_close(ke, md.indexer_k_start_end[1][ids])
            seen.extend(ids.tolist())
            return (
                torch.arange(sum(seq), dtype=torch.float32)
                .expand(len(ids), -1)
                .contiguous()
            )

        def topk(*, logits, lengths, topk, row_starts, batch_idx_list, **kw):
            rows = []
            for r, (base, length, req) in enumerate(
                zip(row_starts, lengths, batch_idx_list)
            ):
                count = min(int(length), topk)
                pos = logits[r, base : base + length].topk(count).indices
                rows.append(
                    torch.nn.functional.pad(
                        table[req, pos], (0, topk - count), value=-1
                    )
                )
            return torch.stack(rows)

        expected_slots = []
        for i, (s, e) in enumerate(zip(seq, ext)):
            for p in range(s - e, s):
                ids = torch.arange(p, max(-1, p - 4), -1)
                expected_slots.append(
                    torch.nn.functional.pad(table[i, ids], (0, 4 - len(ids)), value=-1)
                )
        expected_slots = torch.stack(expected_slots)
        for chunked in (False, True):
            seen.clear()
            with (
                patch.multiple(
                    ix,
                    _is_hip=True,
                    _is_gfx95_supported=True,
                    _use_aiter_preshuffle=True,
                    get_token_to_kv_pool=lambda: keys,
                    dsa_shards_index_k=lambda: False,
                    mqa_logits_should_chunk=lambda **kw: (chunked, 1),
                ),
                patch.object(
                    ix, "dsa_indexer_hip", NS(ragged_mqa_logits=score), create=True
                ),
                patch.object(DSATopKBackend, "topk_transform", side_effect=topk),
            ):
                slots = indexer._get_topk_ragged(fb, 0, Indexed(), Indexed.data, idx_md)
                assert seen == list(range(rank, n, 4))
                torch.testing.assert_close(slots[:n], expected_slots)
                assert slots[n:].eq(-1).all()

        gen = torch.Generator().manual_seed(307)
        full_cache = torch.randn((22 * 256, 1, 5), generator=gen).to(
            torch.float8_e4m3fn
        )
        cache = full_cache[rank::4].contiguous()
        owned = fb.out_cache_loc % 4 == rank
        loc = fb.out_cache_loc[owned].long() // 4
        cache.view(torch.uint8)[loc] = 0  # must read after the native store
        values = full_cache.float()[fb.out_cache_loc.long()].bfloat16()

        # Exercise the actual GLM router, pool write door, DCP span/rank and
        # raw FP8 read view; replace only the Triton scatter instruction.
        pool = b.token_to_kv_pool = mem.DSATokenToKVPool.__new__(mem.DSATokenToKVPool)
        pool.kv_buffer, pool.start_layer = [cache.view(torch.uint8)], 0
        pool.store_dtype, pool.dtype = torch.uint8, cache.dtype
        pool.page_size, pool.size = 64, cache.shape[0] - 64
        pool.use_dsa, pool.dsa_kv_cache_store_fp8, pool.layer_transfer_counter = (
            True,
            False,
            None,
        )

        def store(dst, widened, k, rope, dtype, *, dcp_world_size, dcp_rank):
            torch.testing.assert_close(widened, fb.out_cache_loc)
            assert (dcp_world_size, dcp_rank) == (4, rank)
            rows = pool.owned_write_rows(widened)
            keep = rows >= 0
            packed = torch.cat((k, rope), -1).to(dtype).view(torch.uint8)
            dst[rows[keep].long()] = packed[keep]

        layer = NS(
            layer_id=0,
            is_cross_attention=False,
            tp_q_head_num=16,
            v_head_dim=3,
            head_dim=5,
            scaling=0.25,
        )
        q = torch.randn((n + 1, 64, 5), generator=gen).bfloat16()
        shard = q[:, rank * 16 : (rank + 1) * 16].contiguous()
        tracker = []

        def kernel(**kwargs):
            assert kwargs["q_nope"].shape[1] == 64
            tracker.append(kwargs["q_nope"])
            return _sparse(**kwargs)

        start = (group.transposes, group.gathers)
        with (
            patch.object(mem, "_is_hip", True),
            patch.object(mem, "fp8_dtype", cache.dtype),
            patch.object(
                mem, "set_mla_kv_buffer_triton_fp8_quant", side_effect=store
            ) as writer,
            patch(
                "sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
                kernel,
            ),
        ):
            actual = b.forward_extend(
                shard[..., :3],
                values[..., :3],
                values[..., :3],
                layer,
                fb,
                q_rope=shard[..., 3:],
                k_rope=values[..., 3:],
                topk_indices=slots,
            )
        writer.assert_called_once()
        assert group.transposes == start[0] + 2 and group.gathers == start[1] + 4
        torch.testing.assert_close(torch.cat(tracker), q[rank:n:4, :, :3])
        torch.testing.assert_close(
            cache.view(torch.uint8), full_cache[rank::4].view(torch.uint8)
        )
        expected = _sparse(
            q_nope=q[:n, :, :3],
            q_rope=q[:n, :, 3:],
            kv=full_cache,
            indices=expected_slots.unsqueeze(1),
            sm_scale=0.25,
            d_v=3,
        )[0]
        torch.testing.assert_close(
            actual[:n], expected[:, rank * 16 : (rank + 1) * 16], rtol=0, atol=0
        )
        assert actual[n:].eq(0).all()
        # Existing row-parallel O projection still receives *all* rows and
        # only this rank's original head shard. Check against the full matrix.
        w = torch.randn((64, 3, 7), generator=gen)
        out = torch.einsum(
            "thd,hdv->tv", actual[:n].float(), w[rank * 16 : (rank + 1) * 16]
        )
        dist.all_reduce(out)
        torch.testing.assert_close(
            out, torch.einsum("thd,hdv->tv", expected.float(), w)
        )
        # The cached indexer's ABI and post-attention target hidden rows are unchanged.
        torch.testing.assert_close(
            b.prepare_mtp_seed_indices(slots[[5, 6, 7, 10]], ForwardMode.EXTEND),
            expected_slots[[5, 6, 7, 10]],
        )
        tiny = torch.arange(4 * 2 * 3).reshape(4, 2, 3) + rank * 100
        torch.testing.assert_close(
            rows_to_heads(heads_to_rows(tiny, 4, group), 4, 4, group), tiny
        )


class TestGLMDcpPrefillInterleave(unittest.TestCase):
    def test_quartet_gloo(self):
        with tempfile.TemporaryDirectory() as td:
            mp.start_processes(
                _worker, args=(td + "/store",), nprocs=4, join=True, start_method="fork"
            )

    def test_native_mtp_and_replanning_erase_target_plan(self):
        table = torch.arange(2 * 64, dtype=torch.int32).reshape(2, 64)
        b = _backend(table, 0)
        b.speculative_num_draft_tokens = 6
        b.draft_decode_len = 0
        b._build_topk_v2_plan = lambda _: None  # device kernel only

        def expand(ext, final, *args):
            return torch.cat(
                [
                    torch.arange(n - e + 1, n + 1, dtype=torch.int32)
                    for e, n in zip(ext, final)
                ]
            )

        with (
            get_parallel().override(attn_cp_size=1, attn_dcp_size=4),
            patch.object(be, "seqlens_expand_triton", expand),
            patch.object(be, "_is_hip", True),
            patch.object(be, "is_cuda", return_value=False),
        ):
            for mode in (
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
                ForwardMode.DECODE,
            ):
                fb = NS(
                    forward_mode=mode,
                    logical_forward_mode=mode,
                    batch_size=2,
                    req_pool_indices=torch.arange(2),
                    seq_lens=torch.tensor([10, 14]),
                    seq_lens_cpu=torch.tensor([10, 14]),
                    seq_lens_sum=24,
                    extend_num_tokens=12,
                    extend_seq_lens=torch.tensor([6, 6]),
                    extend_seq_lens_cpu=[6, 6],
                    attn_cp_metadata=None,
                    attn_dcp_metadata=DecodeContextParallelMetadata(
                        dsa_interleave_prefill=True
                    ),
                    global_num_tokens_cpu=None,
                )
                b.init_forward_metadata(fb)
                m = b.forward_metadata
                self.assertIsNone(fb.attn_dcp_metadata)
                self.assertIsNone(m.dcp_interleave)
                self.assertFalse(m.dcp_gathered_prefill)
                rows = (
                    [10, 14]
                    if mode == ForwardMode.DECODE
                    else (
                        list(range(11, 17)) + list(range(15, 21))
                        if mode == ForwardMode.TARGET_VERIFY
                        else list(range(5, 11)) + list(range(9, 15))
                    )
                )
                self.assertEqual(m.dsa_seqlens_expanded.tolist(), rows)
                self.assertEqual(m.page_table_1.shape[0], len(rows))
                self.assertEqual(b.get_indexer_metadata(0, fb).dcp_size, 4)
            # NextN's initial prefill is also labelled EXTEND. A backend with
            # target-only CP switched off must run the native gather/owned planner.
            b.dcp_prefill_cp4 = False
            fb.forward_mode = fb.logical_forward_mode = ForwardMode.EXTEND
            fb.extend_prefix_lens_cpu, fb.extend_prefix_lens = (
                [4, 8],
                torch.tensor([4, 8]),
            )
            fb.attn_dcp_metadata = DecodeContextParallelMetadata(
                dsa_interleave_prefill=True
            )
            for gathered in (False, True):
                plan = (
                    DecodeContextParallelMetadata(dsa_gathered_prefill=True)
                    if gathered
                    else None
                )
                with patch.object(
                    b, "_plan_dcp_gathered_prefill", return_value=plan
                ) as native:
                    b.init_forward_metadata(fb)
                    native.assert_called_once()
                    self.assertIs(fb.attn_dcp_metadata, plan)
                    self.assertIsNone(b.forward_metadata.dcp_interleave)
                    self.assertEqual(b.forward_metadata.dcp_gathered_prefill, gathered)

    def test_gate_and_separate_model_routes(self):
        hf = NS(
            architectures=["GlmMoeDsaForCausalLM"],
            quantization_config={"quant_method": "quark"},
            num_hidden_layers=78,
            num_attention_heads=64,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            index_n_heads=32,
            index_topk=2048,
            num_nextn_predict_layers=1,
        )
        c = dict(
            tp_size=4,
            ep_size=4,
            dcp_size=4,
            nnodes=1,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            moe_dp_size=1,
            attn_cp_size=1,
            enable_prefill_cp=False,
            enable_cp_decode_attn_tp=False,
            cp_strategy=None,
            cp_kv_layout=None,
            quantization=None,
            attention_backend="dsa",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            dsa_prefill_backend="triton",
            dsa_decode_backend="triton",
            kv_cache_dtype="fp8_e4m3",
            page_size=64,
            dsa_topk_backend="sgl-kernel",
            cuda_graph_config=NS(prefill=NS(backend=Backend.DISABLED)),
            disaggregation_mode="null",
            enable_hierarchical_cache=False,
            enable_hisparse=False,
            enable_unified_memory=False,
            enable_kv_cache_sharding=False,
            enable_dsa_cache_layer_split=False,
            enable_dsa_fp4_indexer=False,
            enable_two_batch_overlap=False,
            enable_mixed_chunk=False,
            enable_lora=False,
            speculative_algorithm="EAGLE",
            speculative_num_steps=5,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=6,
            model_path="/model",
            speculative_draft_model_path=None,
        )
        with (
            override_platform(is_hip=True),
            patch(
                "sglang.kernels.arch.current_arch",
                return_value=NS(hip=NS(gcn_arch="gfx950")),
            ),
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        ):
            parallel_hook._validate_dsa_dcp_prefill_cp(NS(**c), hf)
            for diff in (
                dict(tp_size=8),
                dict(ep_size=1),
                dict(dcp_size=1),
                dict(attn_cp_size=4),
                dict(enable_hierarchical_cache=True),
                dict(speculative_algorithm="DFLASH"),
                dict(dsa_prefill_backend="tilelang"),
                dict(enable_dsa_fp4_indexer=True),
            ):
                with self.subTest(diff=diff), self.assertRaises(ValueError):
                    parallel_hook._validate_dsa_dcp_prefill_cp(NS(**(c | diff)), hf)
        mock_attn = NS(dcp_size=4, use_dsa=True, is_nextn=False)
        mix = mla.DeepseekMLAForwardMixin
        with (
            get_parallel().override(dcp_replicate_q_proj=True),
            patch.object(mla, "_is_hip", True),
            patch.object(mla, "dsa_shards_index_k", return_value=False),
        ):
            for mode in ForwardMode:
                fb = NS(
                    forward_mode=mode,
                    logical_forward_mode=mode,
                    eager_mixed_as_extend=False,
                    extend_seq_lens_cpu=[7],
                    attn_dcp_metadata=DecodeContextParallelMetadata(
                        dsa_interleave_prefill=True
                    ),
                )
                self.assertEqual(
                    is_target_prefill(fb, target_enabled=True),
                    mode == ForwardMode.EXTEND,
                )
                self.assertFalse(is_target_prefill(fb, target_enabled=False))
                if mode in (
                    ForwardMode.EXTEND,
                    ForwardMode.TARGET_VERIFY,
                    ForwardMode.DECODE,
                    ForwardMode.DRAFT_EXTEND_V2,
                ):
                    self.assertEqual(
                        mix.is_dcp_mla_decode_phase(mock_attn, fb),
                        mode != ForwardMode.EXTEND,
                    )
                    self.assertEqual(
                        mix.is_dcp_q_replicate_phase(mock_attn, fb),
                        mode != ForwardMode.EXTEND,
                    )
            fb.forward_mode = fb.logical_forward_mode = ForwardMode.EXTEND
            mock_attn.is_nextn = True
            self.assertTrue(mix.is_dcp_mla_decode_phase(mock_attn, fb))
            fb.eager_mixed_as_extend = True
            self.assertFalse(is_target_prefill(fb, target_enabled=True))
            fb.eager_mixed_as_extend = False
            fb.logical_forward_mode = ForwardMode.DECODE
            self.assertFalse(is_target_prefill(fb, target_enabled=True))
            fb.logical_forward_mode, fb.extend_seq_lens_cpu = ForwardMode.EXTEND, [3]
            self.assertFalse(is_target_prefill(fb, target_enabled=True))


if __name__ == "__main__":
    unittest.main()
