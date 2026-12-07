"""Compatibility contract for the two GLM-5.3 external DCP4/PCP4 drafts."""

import torch

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolving_view,
)
from sglang.srt.configs.attention_execution import (
    attention_dcp_size,
    block_draft_backend,
)
from sglang.srt.configs.model_config import AttentionArch, ModelConfig
from sglang.srt.runtime_context import get_platform
from sglang.srt.speculative.dflash_utils import (
    get_dflash_layer_types,
    parse_dflash_draft_config,
)


def validate_resolved_block_draft(server_args):
    """Run *after* handle_server_args (width, aliases, revision and backend).

    Check the same draft-mode ModelConfig the worker loads: inherited/explicit
    unquant may both be None in the args. Neither that nor an HF path name is
    evidence of an unquantized BF16 checkpoint. Never publish speculative knobs.
    """
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    cfg = resolving_view(server_args)
    algo = cfg.speculative_algorithm
    dflash = algo == "DFLASH"
    width = 8 if dflash else 9
    label = f"--enable-dsa-dcp-prefill-cp with {algo}"
    if algo not in ("DFLASH", "DSPARK") or (
        cfg.speculative_num_steps,
        cfg.speculative_eagle_topk,
        cfg.speculative_num_draft_tokens,
    ) != (1, 1, width):
        raise ValueError(
            f"{label} requires resolved steps/top-k/target verify width 1/1/{width}."
        )
    if (
        not cfg.speculative_draft_model_path
        or cfg.speculative_draft_model_path == cfg.model_path
    ):
        raise ValueError(f"{label} needs an external draft checkpoint.")
    if (dflash and cfg.speculative_dspark_block_size is not None) or (
        not dflash and cfg.speculative_dflash_block_size is not None
    ):
        raise ValueError(f"{label} cannot take the other algorithm's block-size flag.")
    if (
        cfg.speculative_adaptive
        or read_ragged_verify_mode() != RaggedVerifyMode.STATIC
        or cfg.speculative_draft_window_size is not None
        or cfg.speculative_dflash_draft_kv_ring
        or cfg.speculative_dspark_lm_head_dtype is not None
    ):
        raise ValueError(
            f"{label} supports fixed-width verify and the checkpoint's own sliding window."
        )
    # DSpark can leave the draft backend unset. Use the actual worker policy:
    # the inherited target DSA backend is unsupported by this draft and falls
    # back to Triton on the already-validated HIP platform.
    platform = get_platform()
    backend = block_draft_backend(
        cfg.speculative_draft_attention_backend or attention_backends_of(cfg)[0],
        algo_label=algo,
        fallback="triton" if platform.is_hip or platform.is_xpu else "flashinfer",
    )
    if backend != "triton" or cfg.speculative_draft_model_quantization not in (
        None,
        "unquant",
    ):
        raise ValueError(f"{label} requires an unquantized Triton draft.")
    draft = ModelConfig.from_server_args(
        server_args,
        model_path=cfg.speculative_draft_model_path,
        model_revision=cfg.speculative_draft_model_revision,
        is_draft_model=True,
    )
    hf = draft.hf_config
    depth, kv_heads, head_dim = (6, 8, 128) if dflash else (3, 64, 64)
    if not (
        hf.architectures == [("DFlash2DraftModel" if dflash else "DSparkDraftModel")]
        and hf.model_type == "qwen3"
        and draft.attention_arch == AttentionArch.MHA
        and draft.quantization is None
        and not getattr(hf, "quantization_config", None)
        and hf.dtype in ("bfloat16", torch.bfloat16)
        and draft.dtype == torch.bfloat16
        and (
            hf.num_hidden_layers,
            hf.hidden_size,
            hf.num_attention_heads,
            hf.num_key_value_heads,
            hf.head_dim,
            hf.vocab_size,
            hf.sliding_window,
        )
        == (depth, 6144, 64, kv_heads, head_dim, 154880, 2048)
        and list(get_dflash_layer_types(hf) or ()) == ["sliding_attention"] * depth
        and attention_dcp_size(
            backend=backend,
            model_config=draft,
            dcp_size=cfg.dcp_size,
            is_draft_worker=True,
            is_dflash=dflash,
            is_dspark=not dflash,
            is_hip=platform.is_hip,
        )
        == 1
    ):
        raise ValueError(
            f"{label} requires the released dense BF16 Qwen3 draft geometry and native TP4 cache."
        )
    parsed = parse_dflash_draft_config(draft_hf_config=hf)
    if dflash:
        supported = (
            not parsed.is_mla
            and parsed.block_size == 8
            and parsed.num_target_layers == 78
            and parsed.target_layer_ids == [5, 19, 33, 47, 61, 75]
            and parsed.mask_token_id == 154856
            and getattr(hf, "is_causal", None) is False
            and (
                parsed.conv_kernel_size,
                parsed.conv_group_size,
                parsed.selector_rank,
                parsed.selector_top_k,
            )
            == (2, 16, 256, 16)
            and not parsed.is_domino
            and parsed.corrector is None
        )
    else:
        from sglang.srt.speculative.dspark_components.dspark_config import (
            get_dspark_sample_from_anchor,
            parse_dspark_draft_config,
        )

        ds = parse_dspark_draft_config(draft_hf_config=hf)
        # get_config already normalized Speculators' one-based aux IDs. Do
        # not offset them again: the target installs the next-layer input hook.
        supported = (
            not ds.is_mla
            and ds.gamma == 8
            and get_dspark_sample_from_anchor(hf)
            and ds.target_layer_ids == [1, 19, 38, 57, 74]
            and ds.mask_token_id == 154856
            and (ds.markov_rank, ds.markov_head_type) == (256, "vanilla")
            and getattr(hf, "sliding_window_non_causal", False) is False
            and getattr(draft.hf_text_config, "is_causal", None) in (None, True)
        )
    if not supported:
        raise ValueError(
            f"{label}: checkpoint block/aux layer/attention or proposal-head contract does not match."
        )
