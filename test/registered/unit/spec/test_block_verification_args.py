import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.fly_config import resolve_fly_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestBlockVerificationArgs(unittest.TestCase):
    def _args(self, **overrides):
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            speculative_use_block_verification=True,
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_supported_algorithms(self):
        for algorithm in ("EAGLE", "EAGLE3", "NEXTN"):
            for use_rejection_sampling in (False, True):
                with self.subTest(
                    algorithm=algorithm, use_rejection_sampling=use_rejection_sampling
                ):
                    args = self._args(
                        speculative_algorithm=algorithm,
                        speculative_use_rejection_sampling=use_rejection_sampling,
                    )
                    handle_speculative_decoding(args)
                    self.assertTrue(
                        resolution_result(args, "speculative_use_block_verification")
                    )
                    self.assertTrue(
                        resolution_result(args, "speculative_use_rejection_sampling")
                    )
                    self.assertEqual(
                        args.speculative_use_rejection_sampling, use_rejection_sampling
                    )

    def test_dflash_family(self):
        """DFLASH/DSPARK sampled drafts publish their own proposal distribution,
        so block verification must not switch on EAGLE's rejection sampling."""
        for algorithm in ("DFLASH", "DSPARK"):
            with self.subTest(algorithm=algorithm):
                args = self._args(speculative_algorithm=algorithm)
                # The per-algorithm handlers need a real draft checkpoint.
                with (
                    mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dflash"),
                    mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dspark"),
                ):
                    handle_speculative_decoding(args)
                self.assertTrue(
                    resolution_result(args, "speculative_use_block_verification")
                )
                self.assertFalse(
                    resolution_result(args, "speculative_use_rejection_sampling")
                )

    def test_other_verification_modes_unchanged(self):
        for use_rejection_sampling in (False, True):
            with self.subTest(use_rejection_sampling=use_rejection_sampling):
                args = self._args(
                    speculative_algorithm="EAGLE3",
                    speculative_use_block_verification=False,
                    speculative_use_rejection_sampling=use_rejection_sampling,
                )
                handle_speculative_decoding(args)
                self.assertFalse(
                    resolution_result(args, "speculative_use_block_verification")
                )
                self.assertEqual(
                    resolution_result(args, "speculative_use_rejection_sampling"),
                    use_rejection_sampling,
                )

    def test_unsupported_configurations(self):
        cases = [
            ({"speculative_algorithm": None}, "only supports EAGLE"),
            ({"speculative_algorithm": "STANDALONE"}, "only supports EAGLE"),
            ({"speculative_algorithm": "NGRAM"}, "only supports EAGLE"),
            ({"device": "cpu"}, "only supports CUDA or ROCm"),
            ({"device": "npu"}, "only supports CUDA or ROCm"),
            # DFLASH/DSPARK serve on NPU, whose chain sampler has no block mode.
            (
                {"speculative_algorithm": "DFLASH", "device": "npu"},
                "only supports CUDA or ROCm",
            ),
            (
                {"speculative_algorithm": "DSPARK", "device": "npu"},
                "only supports CUDA or ROCm",
            ),
            ({"speculative_eagle_topk": 2}, "requires --speculative-eagle-topk=1"),
            ({"speculative_accept_threshold_single": 0.5}, "incompatible"),
            ({"speculative_accept_threshold_acc": 0.5}, "incompatible"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    handle_speculative_decoding(self._args(**overrides))


class TestFlyArgs(unittest.TestCase):
    def _args(self, **overrides):
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            speculative_algorithm="DSPARK",
            speculative_eagle_topk=1,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            speculative_use_fly=True,
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def _handle(self, args, *, is_hip):
        # The DSPARK handler needs a real draft checkpoint.
        with (
            override_platform(is_hip=is_hip),
            mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dspark"),
        ):
            handle_speculative_decoding(args)

    def test_dspark_on_rocm_only(self):
        self._handle(self._args(), is_hip=True)
        cases = [
            (
                {"speculative_algorithm": "EAGLE"},
                True,
                "only supports --speculative-algorithm DSPARK",
            ),
            ({}, False, "only supported on ROCm"),
            (
                {"speculative_use_block_verification": True},
                True,
                "does not support --speculative-use-block-verification",
            ),
        ]
        for overrides, is_hip, message in cases:
            with self.subTest(overrides=overrides, is_hip=is_hip):
                with self.assertRaisesRegex(ValueError, message):
                    self._handle(self._args(**overrides), is_hip=is_hip)

    def test_settings_limits(self):
        """The window default must leave a draft to defer, and the kernels hold
        at most 31 drafts (one accept bit each in an int32) and a top-k of 16."""

        def resolve(gamma, **settings):
            return resolve_fly_config(
                gamma=gamma,
                window_size=settings.get("window_size"),
                entropy_threshold=settings.get("entropy_threshold", 0.5),
                entropy_top_k=settings.get("entropy_top_k", 3),
            )

        self.assertEqual(resolve(2).window_size, 1)
        self.assertEqual(resolve(5).window_size, 2)
        self.assertEqual(resolve(31).window_size, 2)
        self.assertEqual(resolve(5, window_size=4).window_size, 4)
        self.assertEqual(resolve(5, entropy_top_k=16).entropy_top_k, 16)
        cases = [
            (1, {}),
            (32, {}),
            (5, {"window_size": 5}),
            (5, {"window_size": 0}),
            (5, {"entropy_top_k": 0}),
            (5, {"entropy_top_k": 17}),
            (5, {"entropy_threshold": -0.1}),
            (5, {"entropy_threshold": float("nan")}),
        ]
        for gamma, settings in cases:
            with self.subTest(gamma=gamma, **settings):
                with self.assertRaises(ValueError):
                    resolve(gamma, **settings)


if __name__ == "__main__":
    unittest.main()
