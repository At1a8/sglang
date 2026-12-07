from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


def attention_dcp_size(
    *,
    backend: str,
    model_config: ModelConfig,
    dcp_size: int,
    is_draft_worker: bool,
    is_dspark: bool,
    is_hip: bool,
    is_dflash: bool = False,
) -> int:
    """Execution width, shared by attention construction and KV planning."""
    from sglang.srt.configs.model_config import AttentionArch, mla_attention_dcp_size

    if backend == "triton":
        # A dense DFLASH worker injects context KV at every widened allocator
        # slot on each TP rank (different head shards). Its block must read and
        # write those same slots, just like DSpark. MLA DFLASH, by contrast,
        # stores rank-local owner rows and has its own DCP window kernel.
        if (
            is_hip
            and is_draft_worker
            and (
                is_dspark
                or (is_dflash and model_config.attention_arch == AttentionArch.MHA)
            )
        ):
            return 1
        return dcp_size

    if model_config.attention_arch == AttentionArch.MLA:
        return mla_attention_dcp_size(
            model_config.hf_config, dcp_size=dcp_size, is_nextn=is_draft_worker
        )
    return 1
