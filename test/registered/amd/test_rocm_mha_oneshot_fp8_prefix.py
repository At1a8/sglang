"""ROCm block-FP8 MLA dense prefill must project all *materialized* KV rows."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mha_rocm as mha,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestOneShotFp8Prefix(unittest.TestCase):
    def exercise(self, cached, *, dsa=True, dcp=1, lengths=(2, 3), prefix=(1, 2)):
        from contextlib import ExitStack

        h, nope, rope = 2, 2, 2
        n = sum(lengths)
        p = prefix if cached else [0] * len(lengths)
        fb = SimpleNamespace(
            mha_one_shot=True,
            extend_prefix_lens_cpu=p,
            extend_seq_lens_cpu=list(lengths),
            fetch_mha_one_shot_kv_indices=lambda: None,
            attn_dcp_metadata=SimpleNamespace(dcp_local_prefix_kv_indices=None),
        )
        new_lat = (
            torch.arange(n * (nope + rope), dtype=torch.float32).reshape(n, -1) / 8
        )
        fused_normed = new_lat[:, :nope] + 1
        quant = (fused_normed, torch.ones_like(fused_normed))
        new_rope = new_lat[:, nope:].unsqueeze(1)
        full_a, full_rope = [], []
        start = 0
        for i, count in enumerate(lengths):
            full_a.extend(
                (
                    torch.full((p[i], nope), 11.0 + i),
                    fused_normed[start : start + count],
                )
            )
            full_rope.extend(
                (torch.full((p[i], 1, rope), -6.0 - i), new_rope[start : start + count])
            )
            start += count
        full = (torch.cat(full_a), torch.cat(full_rope))

        class KVProjection:
            weight = torch.empty(1, dtype=torch.float8_e4m3fn)
            received = None

            def __call__(self, x):
                self.received = x
                x = x[0] if isinstance(x, tuple) else x
                # Unique latent content in prefix rows; a row-count-only change cannot pass.
                return (torch.cat([x, x * 2], -1).repeat(1, h),)

        layer = SimpleNamespace(
            q_lora_rank=None,
            num_local_heads=h,
            qk_head_dim=nope + rope,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            kv_lora_rank=nope,
            v_head_dim=nope,
            kv_b_proj=KVProjection(),
            rotary_emb=None,
            attn_mha=object(),
            use_dsa=dsa,
            dcp_size=dcp,
            kv_cache_dtype="fp8_e4m3",
            current_attention_backend="dsa",
            q_proj=lambda x: (torch.zeros(n, h * (nope + rope)),),
            kv_a_proj_with_mqa=lambda x: (new_lat,),
            _set_mla_kv_buffer_rocm=lambda *a: None,
            _get_mla_kv_buffer_from_fp8_for_dsa=lambda *a: full,
            _get_mla_kv_buffer_rocm=lambda *a: full,
        )
        layer.kv_a_layernorm = SimpleNamespace(
            weight=torch.ones(nope), variance_epsilon=1e-6
        )
        layer._concat_and_cast_mha_k_rocm = lambda k, r: (
            mha.DeepseekMHARocmForwardMixin._concat_and_cast_mha_k_rocm(layer, k, r)
        )
        with ExitStack() as stack:
            for name, val in (
                ("_use_aiter_gfx95", True),
                ("_is_block_scale_fp8", lambda l: True),
                ("_use_fp8_prefill_attn", False),
                ("emit_transposed_bpreshuffle_scale", lambda *a, **k: False),
                ("_use_aiter_bpreshuffle_gfx95", False),
                ("resolve_attn_backend", lambda fb: object()),
                (
                    "get_exec",
                    lambda: SimpleNamespace(
                        kernel=SimpleNamespace(
                            dsa_decode_backend="triton", dsa_prefill_backend="triton"
                        )
                    ),
                ),
                ("get_token_to_kv_pool", lambda: object()),
                ("all_gather_kv_cache_for_mha_extend", lambda *a: full),
            ):
                stack.enter_context(patch.object(mha, name, val))
            stack.enter_context(
                patch.object(
                    mha,
                    "fused_rms_fp8_group_quant",
                    return_value=(quant, fused_normed, None, None),
                    create=True,
                )
            )
            q, k, v, _ = mha.DeepseekMHARocmForwardMixin.forward_normal_rocm_prepare(
                layer, torch.arange(n), torch.empty(n, 4), fb, None
            )
        self.assertEqual(len(q), n)
        self.assertIs(layer.kv_b_proj.received, full[0] if cached else quant)
        torch.testing.assert_close(k[..., :nope], full[0][:, None, :].expand(-1, h, -1))
        torch.testing.assert_close(k[..., nope:], full[1].expand(-1, h, -1))
        torch.testing.assert_close(v, 2 * full[0][:, None, :].expand(-1, h, -1))

    def test_partial_prefix_projects_prefix_and_extend_not_just_new_rows(self):
        self.exercise(True)
        self.exercise(True, dsa=False)
        self.exercise(True, dsa=False, dcp=2)

    def test_gsm8k_observed_shape_of_1826_queries_and_1890_keys(self):
        self.exercise(True, lengths=(900, 926), prefix=(0, 64))

    def test_zero_prefix_keeps_prequantized_fast_path(self):
        self.exercise(False)


if __name__ == "__main__":
    unittest.main()
