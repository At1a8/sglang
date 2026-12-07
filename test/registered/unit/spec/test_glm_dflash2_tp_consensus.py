"""GLM/gfx95 DFlash2: one proposal, verifier law and committed frontier per TP group."""

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import batch_result_processor as results
from sglang.srt.speculative import dflash_worker_v2 as df
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite as Site
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _defaults(
    group,
    *,
    target="GlmMoeDsaForCausalLM",
    draft="DFlash2DraftModel",
    gfx=True,
    dp=1,
    pp=1,
    ragged=RaggedVerifyMode.STATIC,
):
    runner = NS(
        model_config=NS(hf_config=NS(architectures=[target])),
        spec_aux_config=NS(draft_model_config=NS(hf_config=NS(architectures=[draft]))),
    )
    with (
        patch.object(df, "is_gfx95_supported", return_value=gfx),
        patch.object(df, "get_parallel", return_value=NS(attn_dp_size=dp, pp_size=pp)),
        patch.object(df, "read_ragged_verify_mode", return_value=ragged),
    ):
        return df._glm_dflash2_tp_defaults(runner, group)


def test_scope_and_explicit_ablation(monkeypatch):
    monkeypatch.delenv("SGLANG_SPEC_TP_SYNC", raising=False)
    group = NS(world_size=4, rank_in_group=0)
    expected = {
        Site.DFLASH_TARGET,
        Site.DFLASH_PROPOSAL,
        Site.DFLASH_ACCEPT_GREEDY,
        Site.DFLASH_SELECTOR,
    }
    sites = _defaults(group)
    assert set(sites) == expected
    with envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.override(False):
        sync = SpecTpSync(group, extra_defaults=sites)
        assert all(sync.enabled(s) for s in expected | {Site.DFLASH_MEM})
    for opts in (
        dict(gfx=False),
        dict(dp=2),
        dict(pp=2),
        dict(draft="DSparkDraftModel"),
        dict(target="DeepseekV4ForCausalLM"),
        dict(ragged=RaggedVerifyMode.COMPACT),
    ):
        assert not _defaults(group, **opts)
    assert not _defaults(NS(world_size=1))
    for option in ("init", "off", "all,-dflash-proposal", "20"):
        with envs.SGLANG_SPEC_TP_SYNC.override(option):
            sync = SpecTpSync(group, extra_defaults=sites)
            assert sync.enabled(Site.DFLASH_PROPOSAL) == (option == "20")


def test_optional_host_observer_checks_real_ids_and_lengths(monkeypatch):
    class Observed(Exception):
        pass

    def observe(fmt, records):
        assert records == [("a", 1, True, 2, [38, 91]), ("b", 2, False, 1, [12])]
        raise Observed

    worker = NS(metrics_reporter=NS(snapshot_spec_decode_metrics=lambda *args: None))
    batch = NS(
        spec_algorithm=NS(is_dflash=lambda: True),
        reqs=[NS(rid="a", output_ids=[70]), NS(rid="b", output_ids=[80, 82])],
    )
    monkeypatch.setattr(results.rank_consensus_checker, "enabled", lambda: True)
    monkeypatch.setattr(results.rank_consensus_checker, "assert_same", observe)
    monkeypatch.setattr(results, "get_parallel", lambda: NS(attn_dp_size=1, pp_size=1))
    with pytest.raises(Observed):
        results.SchedulerBatchResultProcessor._settle_spec_v2_verify(
            worker, NS(accept_lens_cpu=[2, 1]), batch, [True, False], [[38, 91], [12]]
        )


class CpuGroup:
    def __init__(self, rank):
        self.rank_in_group = rank
        self.world_size = dist.get_world_size()

    def broadcast(self, tensor, src):
        assert tensor.device.type == "cpu" and tensor.is_contiguous()
        dist.broadcast(tensor, src)


def _rank_main(rank, rendezvous, patched):
    """Negative: original `all` synchronizes predictions/counts but not candidate IDs."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=4,
        init_method="file://" + rendezvous,
        timeout=timedelta(seconds=30),
    )
    try:
        group = CpuGroup(rank)
        cm = nullcontext() if patched else envs.SGLANG_SPEC_TP_SYNC.override("all")
        # With unmodified code this control simply omits the missing producer
        # boundary. The worker's original accept and output construction run.
        with cm:
            worker = df.DFlashWorkerV2.__new__(df.DFlashWorkerV2)
            worker._tp_sync = (
                SpecTpSync(group, extra_defaults=_defaults(group))
                if patched
                else SpecTpSync(group)
            )
            worker._use_triton_accept_bonus = False
            worker.block_size = 8
            worker._draft_feature = worker._draft_confidence = None
            worker._selector_sample = None
            # Every rank starts with a deliberately different prefill sample.
            anchor = torch.tensor([70 + rank, 80 + rank])
            worker._tp_sync.sync(Site.DFLASH_TARGET, anchor)
            assert anchor.tolist() == [70, 80]
            prefix = torch.tensor([865, 1291])
            for sampled in (False, True):
                # First request tests partial accept. Second can accept the full
                # width, so it crosses the length limit on rank 0 but not its peers.
                proposal = torch.tensor(
                    [[70, 4, 6, 8, 10, 12, 14, 16], [80, 31, 32, 33, 34, 35, 36, 37]]
                )
                proposal_ref = proposal.clone()
                if rank:
                    proposal[:, 1] = torch.tensor([40 + rank, 50 + rank])
                local_tokens = proposal[:, 1:]
                ids = torch.stack(
                    (local_tokens, local_tokens, local_tokens + 100, local_tokens),
                    dim=-1,
                )[:, :, ::2]
                q = torch.empty((2, 7, 4))[:, :, ::2]
                q[:, :, 0] = 0.125 if not rank else 0.875
                q[:, :, 1] = 1 - q[:, :, 0]
                worker._selector_sample = (ids, q) if sampled else None
                # These are the rows which are bound to TARGET_VERIFY, *before*
                # accepting any tokens. Do not just sync a post-hoc CPU result.
                if patched:
                    worker._sync_selector_verify_inputs(proposal)
                    torch.testing.assert_close(proposal, proposal_ref)
                    if sampled:
                        canonical_ids, canonical_q = worker._selector_sample
                        root_tokens = proposal_ref[:, 1:]
                        torch.testing.assert_close(
                            canonical_ids,
                            torch.stack((root_tokens, root_tokens + 100), dim=-1),
                        )
                        torch.testing.assert_close(
                            canonical_q, torch.tensor([0.125, 0.875]).expand(2, 7, 2)
                        )

                logits_argmax = torch.tensor(
                    [[4, 6, 19, 0, 0, 0, 0, 0], [31, 32, 33, 34, 35, 36, 37, 98]]
                )
                if rank:
                    logits_argmax.add_(rank)
                # The actual rejection sampler launches GPU kernels. Only its
                # local draws are substituted; the worker's real selector sync,
                # prefix acceptance, bonus insertion and frontier are exercised.
                worker._selector_sampling_accept = lambda **kw: (
                    torch.tensor([2, 7] if rank == 0 else [0, 0], dtype=torch.int32),
                    torch.tensor([19, 98] if rank == 0 else [41, 52]),
                    torch.zeros(2, dtype=torch.int32),
                )
                accept = worker._accept_block(
                    candidates=proposal,
                    next_token_logits=None,
                    sampling_info=NS(facts=NS(all_greedy=not sampled)),
                    draft_input=None,
                    prefix_lens=prefix,
                    bs=2,
                    target_predict=None if sampled else logits_argmax,
                )
                summary = (
                    accept.accept_lens.tolist(),
                    accept.new_seq_lens.tolist(),
                    accept.bonus_tokens.tolist(),
                    [
                        row[:n].tolist()
                        for row, n in zip(accept.tokens, accept.accept_lens.tolist())
                    ],
                )
                all_ranks = [None] * 4
                dist.all_gather_object(all_ranks, summary)
                assert all_ranks[0] == (
                    [3, 8],
                    [868, 1299],
                    [19, 98],
                    [[4, 6, 19], [31, 32, 33, 34, 35, 36, 37, 98]],
                )
                if patched:
                    assert all(x == all_ranks[0] for x in all_ranks)
                else:
                    assert all(x != all_ranks[0] for x in all_ranks[1:])
                    if not sampled:
                        assert all(x[0] == [1, 1] for x in all_ranks[1:])
                    else:
                        # Even syncing accept count and bonus is insufficient:
                        # the committed *tokens* still come from local proposals.
                        assert all(x[:3] == all_ranks[0][:3] for x in all_ranks[1:])
    finally:
        dist.destroy_process_group()


def test_original_all_with_nonidentical_proposals(tmp_path):
    mp.start_processes(
        _rank_main, args=(str(tmp_path / "old"), False), nprocs=4, start_method="fork"
    )


def test_canonical_proposal_and_accept_gloo(tmp_path, monkeypatch):
    monkeypatch.delenv("SGLANG_SPEC_TP_SYNC", raising=False)
    mp.start_processes(
        _rank_main, args=(str(tmp_path / "new"), True), nprocs=4, start_method="fork"
    )
