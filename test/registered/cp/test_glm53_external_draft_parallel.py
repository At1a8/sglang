"""CPU contracts for GLM's external block drafts. No checkpoint, device or server."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.attention_execution import attention_dcp_size
from sglang.srt.configs.model_config import AttentionArch, ModelConfig
from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention import triton_backend as tb
from sglang.srt.layers.attention.dsa.dsa_dcp import dcp_split_rows
from sglang.srt.layers.attention.triton_draft_hip import window_only_block_verify
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.layers.cp import base, interleave
from sglang.srt.layers.cp.bcg.bcg import execute_prefill_cp_bcg
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.mem_cache import kv_cache_configurator as kvc
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
from sglang.srt.mem_cache.kv.alloc import runner_ids as ids
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.models.dflash import DFlash2DraftModel
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative import base_spec_worker as bsw
from sglang.srt.speculative import dflash_worker_v2 as df
from sglang.srt.speculative.dflash_utils import dflash_draft_cell_size_per_token
from sglang.srt.speculative.dspark_components import dspark_worker_v2 as ds
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    PrefillPlacement,
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as Algo
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def draft_config(algo):
    heads, dim = (8, 128) if algo.is_dflash() else (64, 64)
    m = ModelConfig.__new__(ModelConfig)
    m.hf_config = m.hf_text_config = NS(model_type="qwen3", num_key_value_heads=heads)
    m.is_draft_model = True
    m.attention_arch = AttentionArch.MHA
    m.head_dim = m.v_head_dim = dim
    return m


class _LayoutResolved(Exception):
    """Stop worker construction before any model load or device operation."""


class TestExternalDraftParallel(unittest.TestCase):
    def test_existing_dflash_cp_layout_covers_pool_and_spec_sync(self):
        group = NS(world_size=4, rank_in_group=1)
        pcp = interleave.InterleaveCPStrategy(cp_size=4)
        runner = NS(
            spec_algorithm=Algo.DFLASH,
            spec_aux_config=NS(draft_model_config=draft_config(Algo.DFLASH)),
        )
        with (
            get_parallel().override(
                tp_group=group,
                tp_size=4,
                tp_rank=1,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_dp_enabled=False,
                attn_cp_size=4,
                attn_cp_rank=1,
                enable_prefill_cp=True,
                pp_group=NS(is_last_rank=True),
            ),
            patch.object(base, "_STRATEGY", pcp),
            patch.object(df, "get_schedule", return_value=NS(page_size=64)),
            patch.object(
                df, "get_spec", return_value=NS(speculative_draft_window_size=None)
            ),
            patch.object(df, "SIMULATE_ACC_LEN", -1),
            patch(
                "sglang.srt.model_loader.utils.get_model_architecture",
                return_value=(DFlash2DraftModel, "DFlash2DraftModel"),
            ),
            patch.object(df, "get_pp_stage_load_group", side_effect=_LayoutResolved),
        ):
            w = df.DFlashWorkerV2.__new__(df.DFlashWorkerV2)
            with self.assertRaises(_LayoutResolved):
                df.DFlashWorkerV2.__init__(
                    w, None, 1, 0, NS(model_runner=runner, device="cpu")
                )
            self.assertIs(w.draft_parallel_layout.tp_group, group)
            self.assertTrue(w.draft_parallel_layout.disable_cp)
            self.assertIs(w._tp_sync._tp_group, group)

            def alloc(**kwargs):
                self.assertIsNone(base.get_cp_strategy())
                self.assertEqual(get_parallel().attn_tp_size, 4)
                self.assertEqual(draft_config(Algo.DFLASH).get_num_kv_heads(4), 2)

            w.corrector = None
            w._draft_worker = NS(alloc_memory_pool=alloc)
            with patch.object(
                df, "get_spec", return_value=NS(speculative_dflash_draft_kv_ring=False)
            ):
                w.alloc_memory_pool()
            self.assertIs(base.get_cp_strategy(), pcp)

    def test_dspark_model_pool_backend_share_the_draft_tp(self):
        parallel = get_parallel()
        group = NS(world_size=4, rank_in_group=2)
        pcp = interleave.InterleaveCPStrategy(cp_size=4)
        for cp, dcp in ((1, 1), (4, 1), (1, 4)):
            with (
                self.subTest(cp=cp, dcp=dcp),
                parallel.override(
                    tp_size=4,
                    tp_group=group,
                    tp_rank=2,
                    pp_group=NS(is_last_rank=True),
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    attn_dp_enabled=False,
                    attn_cp_size=cp,
                    attn_cp_rank=2 if cp == 4 else 0,
                    attn_tp_size=4 // cp,
                    attn_tp_rank=0 if cp == 4 else 2,
                    attn_dcp_size=dcp,
                    moe_ep_size=4,
                    enable_prefill_cp=cp > 1,
                    cp_strategy="interleave" if cp > 1 else None,
                    cp_kv_layout=None,
                ),
                patch.object(base, "_STRATEGY", pcp if cp > 1 else False),
                patch.object(ds, "get_schedule", return_value=NS(page_size=64)),
                patch.object(ds, "is_hip", return_value=True),
                patch.object(
                    ds, "draft_uses_compressed_kv_attention", return_value=False
                ),
                patch.object(ds, "get_disagg", side_effect=_LayoutResolved),
            ):
                model = draft_config(Algo.DSPARK)
                target = NS(
                    device="cpu",
                    model_runner=NS(
                        spec_algorithm=Algo.DSPARK,
                        spec_aux_config=NS(draft_model_config=None),
                    ),
                )
                worker = ds.DSparkWorkerV2.__new__(ds.DSparkWorkerV2)
                with self.assertRaises(_LayoutResolved):
                    ds.DSparkWorkerV2.__init__(worker, None, 2, 0, target)
                self.assertEqual(worker.draft_parallel_layout.attn_tp_size, 4)
                self.assertEqual(worker.draft_parallel_layout.disable_cp, cp > 1)

                def check_draft_scope(**kwargs):
                    self.assertEqual(
                        (
                            parallel.tp_size,
                            parallel.attn_tp_size,
                            parallel.attn_cp_size,
                        ),
                        (4, 4, 1),
                    )
                    self.assertIsNone(base.get_cp_strategy())
                    self.assertEqual(
                        parallel.attn_dcp_size, dcp
                    )  # allocator owner width stays put
                    self.assertEqual(
                        model.get_num_kv_heads(parallel.attn_tp_size, dcp), 16
                    )

                with worker._draft_context():
                    check_draft_scope()
                worker._draft_worker = NS(
                    alloc_memory_pool=Mock(side_effect=check_draft_scope)
                )
                worker._static_epilogue_needs_draft_fold = False
                req, alloc = object(), object()
                worker.alloc_memory_pool(
                    req_to_token_pool=req, token_to_kv_pool_allocator=alloc
                )
                passed = worker._draft_worker.alloc_memory_pool.call_args.kwargs
                self.assertIs(passed["req_to_token_pool"], req)
                self.assertIs(passed["token_to_kv_pool_allocator"], alloc)
                self.assertEqual(parallel.attn_cp_size, cp)
                self.assertIs(base.get_cp_strategy(), pcp if cp > 1 else None)

    def test_hip_dcp_keeps_target_and_mla_dflash_owner_width(self):
        for arch, algo, draft, hip, width in (
            (AttentionArch.MHA, Algo.DFLASH, True, True, 1),
            (AttentionArch.MHA, Algo.DSPARK, True, True, 1),
            (AttentionArch.MLA, Algo.DFLASH, True, True, 4),
            (AttentionArch.MLA, Algo.DSPARK, True, True, 1),
            (AttentionArch.MLA, Algo.DFLASH, False, True, 4),
            (AttentionArch.MHA, Algo.EAGLE, True, True, 4),
            (AttentionArch.MHA, Algo.DFLASH, True, False, 4),
        ):
            with self.subTest(arch=arch, algo=algo, draft=draft, hip=hip):
                self.assertEqual(
                    attention_dcp_size(
                        backend="triton",
                        model_config=NS(attention_arch=arch),
                        dcp_size=4,
                        is_draft_worker=draft,
                        is_hip=hip,
                        is_dspark=algo.is_dspark(),
                        is_dflash=algo.is_dflash(),
                    ),
                    width,
                )

    def test_runtime_dcp_width_widened_ids_and_window_at_page_turns(self):
        # Two requests, reversed lanes, non-contiguous pages. The prefix reads
        # cross both a DCP logical page (4*64) and the 2048-token window.
        n = 2059
        pages = torch.arange(20).reshape(2, 10).roll(3, dims=1) + 1
        table = (pages[:, :, None] * 256 + torch.arange(256)).reshape(2, -1)
        reqs, lens = torch.tensor([1, 0]), torch.tensor([n, 511])
        for algo in (Algo.DFLASH, Algo.DSPARK):
            with self.subTest(algo=algo):
                stride = 8 if algo.is_dflash() else 9
                slots = torch.stack(
                    [table[r, s : s + stride] for r, s in zip(reqs, lens)]
                ).flatten()
                model = draft_config(algo)
                width = self._runtime_triton_width(algo, model)
                self.assertEqual(width, 1)
                rows = kvc.draft_loc_space_scale(
                    hf_config=model.hf_config, use_mla_backend=False, dcp_size=4
                )
                self.assertEqual(rows, 4 // width)
                cell = dflash_draft_cell_size_per_token(
                    draft_model_config=model,
                    draft_num_layers=6 if algo.is_dflash() else 3,
                    draft_kv_cache_dtype=torch.float8_e4m3fn,
                    tp_size=4,
                )
                self.assertEqual(cell * rows, (3072 if algo.is_dflash() else 6144) * 4)

                pool = NS(
                    id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key="allocator")},
                    layer_router=NS(sub_pool=lambda _: None),
                )
                reader = ids.RunnerIds(
                    req_to_token=table,
                    token_to_kv_pool=pool,
                    token_to_kv_pool_allocator=None,
                    page_size=64,
                    device="cpu",
                    is_draft_worker=True,
                )
                plan = reader.plan(
                    req_pool_indices=reqs,
                    seq_lens=lens,
                    seq_lens_cpu=lens,
                    write_virtual=slots,
                    read_extent=stride,
                )
                batch = NS()
                plan.bind(batch, reader, cols=None if algo.is_dflash() else slice(0, 8))
                block_slots = slots.view(2, stride)[:, :8].reshape(-1)
                self.assertTrue(torch.equal(batch.out_cache_loc, block_slots))
                sink = Mock()
                backend = NS(dcp_size=width, kv_layers=NS(layer=lambda _: sink))
                loc = KVWriteLoc.for_batch(batch)
                k = v = torch.arange(16)
                tb.TritonAttnBackend._set_kv_buffer(
                    backend, batch, NS(layer_id=0), loc, k, v
                )
                self.assertIs(sink.store.call_args.args[1], loc)
                self.assertNotIn("dcp_kv_mask", sink.store.call_args.kwargs)

                # Substitute only the device CSR gather. All routing, bounds,
                # offsets and id spaces are those of the production backend.
                def gather(src, lanes, counts, ptr, start, out, stride, **kwargs):
                    self.assertEqual(kwargs["ENTRY_PAGE_SIZE"], 1)
                    for i, lane in enumerate(lanes):
                        out[ptr[i] : ptr[i + 1]] = src[
                            lane, start[i] : start[i] + counts[i]
                        ]

                kernel = {(2, 1): gather}
                with patch.object(ids, "create_flashinfer_kv_indices_triton", kernel):
                    ptr, read, lengths, offsets = tb.update_sliding_window_buffer(
                        torch.zeros(3, dtype=torch.int32),
                        reader,
                        plan,
                        reqs,
                        2047,
                        lens,
                        2,
                        device="cpu",
                        token_to_kv_pool=pool,
                    )
                self.assertEqual(ptr.tolist(), [0, 2047, 2558])
                self.assertEqual(lengths.tolist(), [2047, 511])
                self.assertEqual(offsets.tolist(), [12, 0])
                self.assertTrue(
                    torch.equal(read, torch.cat([table[1, 12:n], table[0, :511]]))
                )

    def test_native_verify_widths_and_commit_only_accepted_global_rows(self):
        prefix = torch.tensor([255, 2047], dtype=torch.int32)
        for width in (8, 9):
            seq = prefix[:, None] + torch.arange(1, width + 1, dtype=torch.int32)
            covered = []
            for rank in range(4):
                target = dsa_backend.DeepseekSparseAttnBackend.__new__(
                    dsa_backend.DeepseekSparseAttnBackend
                )
                # GLM replicates index-K, stripes latent KV. Unlike Kimi-K3.1,
                # every indexer query scores its uncollapsed logical prefix.
                target.dsa_shards_index_k = False
                target.attn_dcp_size, target.attn_dcp_rank = 4, rank
                target.speculative_num_draft_tokens = width
                with (
                    patch.object(
                        dsa_backend, "get_platform", return_value=NS(is_sm100=False)
                    ),
                    get_parallel().override(
                        dcp_group=NS(world_size=4, rank_in_group=rank)
                    ),
                ):
                    local = target._build_paged_mqa_schedule_2d_ctx_lens(
                        ForwardMode.TARGET_VERIFY, prefix + width, seq.flatten(), 2
                    )
                    _, _, lo, hi = dcp_split_rows(seq.numel())
                    covered.extend(range(lo, hi))
                torch.testing.assert_close(local.reshape_as(seq), seq)
            self.assertEqual(covered, list(range(seq.numel())))

            # Emulate only the row store at the bottom of the real CPU
            # prefix-valid writer; columns after each request's accept stay put.
            locs = (seq + torch.tensor([[2048], [0]], dtype=seq.dtype)).long()
            committed = torch.tensor([1, width - 1])
            hidden = torch.arange(2 * width).view(-1, 1)
            buffer = torch.full((4096, 1), -1, dtype=hidden.dtype)
            pool = NS(k_buffer=[buffer])
            pool.set_kv_buffer = lambda _, loc, k, v, *a, **kw: buffer.index_copy_(
                0, loc.loc, k
            )

            def commit(
                *,
                target_hidden,
                cache_loc,
                cache_loc_2d,
                positions,
                commit_lens,
                **kwargs,
            ):
                torch.testing.assert_close(cache_loc.view_as(locs), locs)
                torch.testing.assert_close(positions, (seq - 1).flatten())
                memory_pool._set_mha_kv_buffer_prefix_valid(
                    pool,
                    NS(layer_id=0),
                    cache_loc_2d,
                    commit_lens,
                    target_hidden,
                    target_hidden,
                )

            with patch.multiple(memory_pool, _is_cuda=False, _is_hip=False):
                if width == 9:
                    plan = object()
                    inject = NS(
                        swa_ring_size=None,
                        ids_for=lambda p: locs.flatten() if p is plan else None,
                        inject_target_hidden=commit,
                    )
                    TargetVerifyExecutor.commit_hidden(
                        NS(kv_injector=inject, verify_num_draft_tokens=width),
                        batch=None,
                        layout=None,
                        hidden_strided=None,
                        run_compact=False,
                        bs=2,
                        verify_window=NS(
                            iteration_ids=plan,
                            verify_cache_loc_2d=locs,
                            positions_2d=seq - 1,
                        ),
                        logits_output=NS(hidden_states=hidden),
                        commit_lens=committed,
                    )
                else:
                    commit(
                        target_hidden=hidden,
                        cache_loc=locs.flatten(),
                        cache_loc_2d=locs,
                        positions=(seq - 1).flatten(),
                        commit_lens=committed,
                    )
            expected = torch.full_like(buffer, -1)
            for row, count in enumerate(committed.tolist()):
                expected[locs[row, :count]] = hidden.view(2, width, 1)[row, :count]
            torch.testing.assert_close(buffer, expected)

    def test_window_only_rail_requires_an_all_sliding_draft(self):
        for algo in (Algo.DFLASH, Algo.DSPARK):
            m = NS(
                architectures=[
                    "DFlash2DraftModel" if algo.is_dflash() else "DSparkDraftModel"
                ],
                num_hidden_layers=3,
                layer_types=["sliding_attention"] * 3,
            )
            r = NS(
                is_draft_worker=True, model_config=NS(hf_config=m), spec_algorithm=algo
            )
            b = NS(
                use_mla=False,
                dcp_size=1,
                enable_deterministic=False,
                dllm_block_size=None,
                window_lengths={"full": 2047},
            )
            with envs.SGLANG_ROCM_BLOCK_DRAFT_WINDOW_INDICES_ONLY.override(True):
                self.assertTrue(window_only_block_verify(b, r))
                r.is_draft_worker = False
                self.assertFalse(window_only_block_verify(b, r))
                r.is_draft_worker, b.dcp_size = True, 4
                self.assertFalse(window_only_block_verify(b, r))
                b.dcp_size, m.layer_types[-1] = 1, "full_attention"
                self.assertFalse(window_only_block_verify(b, r))

    def _runtime_triton_width(self, algo, model):
        # Execute backend construction through the actual width/rank selection.
        # Nothing past here can run on a host without a Triton device.
        model.get_max_num_attention_heads = Mock(side_effect=_LayoutResolved)
        runner = NS(
            model_config=model,
            spec_algorithm=algo,
            is_draft_worker=True,
            req_to_token_pool=NS(size=2, row_width=3000, req_to_token=None),
            sliding_window_size=2047,
            token_to_kv_pool=None,
            token_to_kv_pool_allocator=None,
            runner_ids=NS(is_translating=False),
            decode_num_tokens_per_req=lambda: 8,
        )
        backend = tb.TritonAttnBackend.__new__(tb.TritonAttnBackend)
        with (
            get_parallel().override(attn_tp_size=4, attn_dcp_size=4, attn_dcp_rank=2),
            patch.object(tb, "_is_hip", True),
            patch.object(tb, "_hip", Mock(), create=True),
            patch.object(tb, "is_gfx95_supported", return_value=False),
            patch.object(tb, "use_gfx115_kernels", return_value=False),
            patch.object(
                tb,
                "get_exec",
                return_value=NS(
                    kernel=NS(enable_lean_attention=False), dllm=NS(dllm_algorithm=None)
                ),
            ),
            patch.object(
                tb,
                "get_spec",
                return_value=NS(
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=8,
                    speculative_num_steps=1,
                ),
            ),
            self.assertRaises(_LayoutResolved),
        ):
            tb.TritonAttnBackend.__init__(backend, runner)
        return backend.dcp_size

    def test_ragged_prefill_gathers_packed_aux_before_eager_and_bcg_logits(self):
        total, physical = 11, 4
        pcp = interleave.InterleaveCPStrategy(cp_size=4)
        for features in (5, 6):
            hidden = torch.arange(total)[:, None]
            packed = AuxHiddenStatePacker(features)
            for f in range(features):
                packed.capture(hidden + 100 * (f + 1))
            aux = packed.finalize()
            for rank in range(4):
                with self.subTest(features=features, rank=rank):

                    def shard(value, which, fill):
                        result = value.new_full((physical, value.shape[1]), fill)
                        rows = value[which::4]
                        result[: len(rows)] = rows
                        return result

                    def all_gather(out, sent):
                        full = hidden if sent.shape[1] == 1 else aux
                        self.assertTrue(torch.equal(sent, shard(full, rank, 0)))
                        out.copy_(torch.cat([shard(full, r, 0) for r in range(4)]))

                    locals_ = shard(hidden, rank, -1), shard(aux, rank, -9)
                    fwd = NS(
                        input_ids=hidden.flatten(),
                        positions=torch.arange(total),
                        extend_seq_lens_cpu=[1, 3, 7],
                        forward_mode=ForwardMode.EXTEND,
                        attn_cp_metadata=interleave.InterleaveContextParallelMetadata(
                            total_seq_lens=total,
                            bs=3,
                            per_rank_logical_token=[3, 3, 3, 2],
                            per_rank_actual_token=[physical] * 4,
                            max_rank_len=[physical] * 4,
                        ),
                    )
                    model = NS(
                        pp_group=NS(is_last_rank=True),
                        model=lambda *a, **k: locals_,
                        prepare_cp_inputs=lambda b, **k: (hidden, b.positions, {}),
                        capture_aux_hidden_states=True,
                        lm_head=object(),
                        logits_processor=lambda ids, h, head, meta, a, **k: (h, a),
                    )
                    runner = NS(
                        model_runner=NS(model=model),
                        backend=NS(replay=lambda *a, **k: locals_),
                        prefill_cp_bcg_input=NS(live_local_tokens=physical),
                        _prefill_forward_context=lambda *a, **k: nullcontext(),
                    )
                    with (
                        patch.object(base, "_STRATEGY", pcp),
                        get_parallel().override(
                            attn_cp_rank=rank, attn_cp_size=4, attn_cp_group=object()
                        ),
                        patch.object(
                            interleave, "is_allocation_symmetric", return_value=False
                        ),
                        patch.object(
                            interleave,
                            "use_symmetric_memory",
                            return_value=nullcontext(),
                        ),
                        patch.object(
                            interleave,
                            "attn_cp_all_gather_into_tensor",
                            side_effect=all_gather,
                        ),
                        patch(
                            "sglang.srt.layers.cp.utils.get_moe_a2a_backend",
                            return_value=NS(is_none=lambda: True),
                        ),
                        patch.object(torch.cuda, "current_stream", return_value=None),
                    ):
                        self.assertTrue(is_cp_active(fwd))
                        for result in (
                            EagerRunner._execute_extend_cp(runner, fwd, {}),
                            execute_prefill_cp_bcg(
                                runner, fwd, fwd, physical * 4, total
                            ),
                        ):
                            torch.testing.assert_close(result[0], hidden)
                            torch.testing.assert_close(result[1], aux)
                        for mode in (
                            ForwardMode.TARGET_VERIFY,
                            ForwardMode.DRAFT_EXTEND_V2,
                            ForwardMode.DECODE,
                        ):
                            self.assertFalse(is_cp_active(NS(forward_mode=mode)))

    def test_prefill_injection_rejects_missing_rows_but_accepts_selected_rows(self):
        placement = PrefillPlacement(
            torch.tensor([10, 4, 6]), torch.tensor([7, 8, 15]), None, None, None
        )
        injector = TargetHiddenKvInjector.__new__(TargetHiddenKvInjector)
        injector._inject = Mock()
        kwa = dict(target_hidden=torch.ones(2, 5), target_hidden_is_projected=False)
        with self.assertRaisesRegex(ValueError, "2 target hidden rows for 3"):
            injector.inject_prefill(placement, token_indices=None, **kwa)
        injector._inject.assert_not_called()
        injector.inject_prefill(placement, token_indices=torch.tensor([2, 0]), **kwa)
        self.assertEqual(
            injector._inject.call_args.kwargs["cache_loc"].tolist(), [6, 10]
        )
        self.assertEqual(
            injector._inject.call_args.kwargs["positions"].tolist(), [15, 7]
        )

    def test_full_hicache_sidecar_follows_target_page_indices(self):
        for algo, depth in ((Algo.DFLASH, 6), (Algo.DSPARK, 3)):
            with self.subTest(algo=algo):
                pool = NS(
                    layer_num=depth,
                    size=6400,
                    follows_target_swa_ids=False,
                    layer_router=NS(sub_pool=lambda _: None, wrapped_view=lambda: None),
                )
                draft = NS(
                    token_to_kv_pool=pool,
                    runner_ids=NS(is_fused_draft=False),
                    model_config=NS(
                        hf_config=NS(
                            architectures=["DSparkDraftModel"], model_type="qwen3"
                        )
                    ),
                )
                target = NS(spec_algorithm=algo, token_to_kv_pool=object())
                worker = NS(
                    target_worker=NS(model_runner=target),
                    _draft_model_runners=lambda: (draft,),
                )
                with (
                    patch.object(
                        bsw,
                        "get_memory",
                        return_value=NS(
                            enable_hierarchical_cache=True,
                            enable_unified_cache_external_linker=False,
                        ),
                    ),
                    get_parallel().override(attn_dcp_size=1),
                ):
                    plan = bsw.BaseSpecWorker._build_hicache_draft_plan(worker)
                self.assertEqual(plan.mode, bsw.HiCacheDraftMode.SIDECAR)
                tree = NS(
                    cache_controller=NS(
                        page_size=64,
                        transfer_layer_id_max=78,
                        mem_pool_host=NS(logical_size=12800),
                    )
                )
                with (
                    patch.object(
                        assembler,
                        "prepare_host_pool_config",
                        return_value=NS(
                            root=pool,
                            pool_infos={PoolName.KV: NS(buffer_info=object())},
                            sidecars=[],
                        ),
                    ),
                    patch.object(
                        assembler,
                        "_build_mha_mla_host_pool",
                        return_value=NS(layer_num=depth),
                    ) as host,
                    patch.object(assembler, "_get_allocator_type"),
                    patch.object(
                        assembler,
                        "get_memory",
                        return_value=NS(hicache_mem_layout="layer_first"),
                    ),
                ):
                    (spec,), (entry,) = assembler.build_hicache_draft_sidecars(
                        tree_cache=tree, draft_device_pools=plan.device_pools
                    )
                self.assertIs(entry.device_pool, pool)
                self.assertEqual(
                    (entry.layer_mapper(0), entry.layer_mapper(depth - 1)),
                    (0, depth - 1),
                )
                self.assertEqual(host.call_args.kwargs["host_token_capacity"], 12800)
                self.assertEqual(
                    (spec.pool_name, spec.indices_from_pool),
                    (PoolName.DRAFT, PoolName.KV),
                )
                transfer = PoolTransfer(
                    name=spec.pool_name, indices_from_pool=spec.indices_from_pool
                )
                group = NS(anchor_entry=NS(name=PoolName.KV))
                for device_ids in (torch.tensor([73, 74]), torch.tensor([337, 338])):
                    host_ids = torch.tensor([31, 32])
                    HostPoolGroup.resolve_host_transfers(
                        group,
                        [transfer],
                        primary_device_indices=device_ids,
                        primary_host_indices=host_ids,
                    )
                    self.assertIs(transfer.host_indices, host_ids)
                    self.assertIs(transfer.device_indices, device_ids)
                    transfer.device_indices = transfer.host_indices = None


if __name__ == "__main__":
    unittest.main()
