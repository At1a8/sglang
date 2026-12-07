"""Verify that window-only draft metadata drops only the unused full-prefix pack."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.triton_draft_hip import window_only_block_verify
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDenseDraftVerifyIndices(unittest.TestCase):
    def test_feature_boundary(self):
        for arch, algo, layers in (
            ("DFlash2DraftModel", SpeculativeAlgorithm.DFLASH, 6),
            ("DSparkDraftModel", SpeculativeAlgorithm.DSPARK, 3),
        ):
            cfg = SimpleNamespace(
                architectures=[arch],
                num_hidden_layers=layers,
                layer_types=["sliding_attention"] * layers,
            )
            runner = SimpleNamespace(
                is_draft_worker=True,
                spec_algorithm=algo,
                model_config=SimpleNamespace(hf_config=cfg),
            )
            backend = SimpleNamespace(
                use_mla=False,
                dcp_size=1,
                enable_deterministic=False,
                dllm_block_size=None,
                window_lengths={"full": 2047},
            )
            flag = envs.SGLANG_ROCM_BLOCK_DRAFT_WINDOW_INDICES_ONLY
            with flag.override(False):
                self.assertFalse(window_only_block_verify(backend, runner))
            with flag.override(True):
                self.assertTrue(window_only_block_verify(backend, runner))
                for obj, field, value in (
                    (runner, "is_draft_worker", False),
                    (runner, "spec_algorithm", SpeculativeAlgorithm.EAGLE),
                    (cfg, "architectures", ["GlmMoeDsaForCausalLM"]),
                    (backend, "use_mla", True),
                    (backend, "enable_deterministic", True),
                    (backend, "dcp_size", 4),
                    (backend, "window_lengths", {}),
                    (backend, "dllm_block_size", 8),
                    (cfg, "layer_types", ["sliding_attention"] * (layers - 1)),
                    (
                        cfg,
                        "layer_types",
                        ["sliding_attention"] * (layers - 1) + ["full_attention"],
                    ),
                ):
                    with (
                        self.subTest(arch=arch, field=field),
                        patch.object(obj, field, value),
                    ):
                        self.assertFalse(window_only_block_verify(backend, runner))

    def test_graph_pack_elided_but_offsets_and_window_rail_unchanged(self):
        previous = None
        seq_lens = torch.tensor([31999, 2049], dtype=torch.int32)
        reqs = torch.tensor([3, 5], dtype=torch.int32)
        spec = SimpleNamespace(num_tokens_per_req=8, custom_mask=None)
        for only_window in [False, True]:
            b = TritonAttnBackend.__new__(TritonAttnBackend)
            b.verify_reads_window_kv_only = only_window
            b.mla_dcp_window_verify = None
            b._verify_mask = None
            b.device = "cpu"
            b.qo_indptr = torch.zeros(3, dtype=torch.int32)
            b.kv_indptr = torch.zeros_like(b.qo_indptr)
            b.mask_indptr = torch.zeros_like(b.qo_indptr)
            b.cuda_graph_kv_indices = torch.empty(
                sum(seq_lens.tolist()), dtype=torch.long
            )
            b.runner_ids = Mock()
            b._window_rails = Mock()
            with patch(
                "sglang.srt.layers.attention.triton_backend.is_gfx95_supported",
                return_value=True,
            ):
                qo, kv, mask, mask_indptr = b._update_target_verify_buffers(
                    None, 2, seq_lens, spec, reqs
                )
            b._window_rails.assert_called_once()
            self.assertTrue(torch.equal(b._window_rails.call_args.args[2], seq_lens))
            self.assertTrue(b._window_rails.call_args.kwargs["graph"])
            self.assertIsNone(mask)
            self.assertEqual(
                b.runner_ids.pack_read_stream.call_count, int(not only_window)
            )
            values = (qo.tolist(), kv.tolist(), mask_indptr.tolist())
            if previous is not None:
                self.assertEqual(values, previous)
            previous = values


if __name__ == "__main__":
    unittest.main()
