# SPDX-License-Identifier: Apache-2.0
"""Operator-local CP on the existing DCP quartet; no alternate weight layout.

The indexer and its public top-k use *widened allocator slots*. An MLA cache
row, in contrast, is stored only on slot % W, at slot // W. Exchange the
post-RoPE TP query heads for interleaved rows, read complete native pages,
then exchange the result back to the original TP heads before V/O projection.
"""

from dataclasses import dataclass

import torch

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode


def is_target_prefill(
    batch, *, target_enabled: bool, external_aux: bool = False
) -> bool:
    return (
        target_enabled
        and batch.forward_mode == ForwardMode.EXTEND
        and batch.logical_forward_mode == ForwardMode.EXTEND
        and getattr(batch, "_original_forward_mode", None) in (None, ForwardMode.EXTEND)
        and getattr(batch, "actual_forward_mode", None) in (None, ForwardMode.EXTEND)
        and not batch.eager_mixed_as_extend
        and (not external_aux or batch.capture_hidden_mode == CaptureHiddenMode.FULL)
        and sum(batch.extend_seq_lens_cpu) >= 4
    )


def finish_external_prefill_aux(
    result, *, live_rows, physical_rows, hidden_size, layer_count
):
    """The inverse CP transpose and ordinary TP layer boundaries have already
    restored global token order. No CP gather here: only drop TP tail padding.
    Never substitute the last hidden state or a pruned/local capture for FULL.
    """
    aux = result.hidden_states
    if (
        aux is None
        or aux.ndim != 2
        or not (0 < live_rows <= aux.shape[0] <= physical_rows)
        or layer_count <= 0
        or aux.shape[1] != layer_count * hidden_size
        or result.hidden_states_token_indices is not None
    ):
        raise ValueError(
            f"DCP4 block draft needs {live_rows} global FULL prefill rows and {layer_count} aux features."
        )
    result.hidden_states = aux[:live_rows]
    return result


def _per_rank(end, rank, width):
    """Number of token positions i < end with i % width == rank."""
    return (end + width - 1 - rank) // width


def _exchange(x, group):
    # Neither a cast nor a reduction. PyNCCL need not implement FP8.
    send = x.contiguous()
    recv = torch.empty_like(send)
    group.all_to_all_single(recv.view(torch.uint8), send.view(torch.uint8))
    return recv


def _pad_rows(x, count):
    if x.shape[0] == count:
        return x
    assert x.shape[0] < count
    out = x.new_zeros((count, *x.shape[1:]))
    out[: x.shape[0]].copy_(x)
    return out


def heads_to_rows(x, live, group):
    """[T,H/W,D] -> [my live interleaved T/W,H,D], head rank order unchanged."""
    width = group.world_size
    per = _per_rank(live, 0, width)
    padded = _pad_rows(x[:live], per * width)
    send = padded.reshape(per, width, *x.shape[1:]).transpose(0, 1)
    recv = _exchange(send, group)
    local = recv.transpose(0, 1).reshape(per, width * x.shape[1], x.shape[2])
    return local[: _per_rank(live, group.rank_in_group, width)]


def rows_to_heads(x, live, physical, group):
    """Inverse of heads_to_rows, zeroing physical TP padding before the FFN."""
    width = group.world_size
    per = _per_rank(live, 0, width)
    padded = _pad_rows(x, per)
    send = padded.reshape(per, width, -1, x.shape[-1]).transpose(0, 1)
    recv = _exchange(send, group)
    ordered = recv.transpose(0, 1).reshape(per * width, -1, x.shape[-1])
    return _pad_rows(ordered[:live], physical)


@dataclass(frozen=True)
class _PageGroup:
    start: int  # global, flattened query offsets; not per-request positions
    end: int
    pages: torch.Tensor  # sorted allocator page IDs, including shared prefixes once


@dataclass(frozen=True)
class DsaDcpInterleavePlan:
    live: int
    page_size: int  # physical rows in one owner's shard of a widened page
    groups: tuple

    @classmethod
    def build(cls, table, seq_lens, extend_lens, page_size, width, *, budget=131072):
        """Bound per-layer gather scratch to one group (or one long request).

        A widened allocation page has W * page_size slots. Pages can be reused
        across requests and non-monotone in every request. Never assume that
        the token's CP compute owner is also the allocator slot's DCP owner.
        """
        span = width * page_size
        groups, page_ids = [], []
        start = end = slots = 0

        def finish():
            groups.append(
                _PageGroup(start, end, torch.cat(page_ids).unique(sorted=True))
            )

        for i, (n, e) in enumerate(zip(seq_lens, extend_lens, strict=True)):
            if not 0 <= e <= n <= table.shape[1]:
                raise ValueError(
                    f"Bad DCP prefill lengths: {e=}, {n=}, width={table.shape[1]}"
                )
            if e == 0:
                continue
            rounded = (n + span - 1) // span * span
            if page_ids and slots + rounded > budget:
                finish()
                page_ids, start, slots = [], end, 0
            # Use live slots, not the first slot of each *position* page.
            # This also handles a prefix produced by an earlier MTP step.
            page_ids.append(
                table[i, :n].clamp_min(0) // span
            )  # sink page for invalid slots
            slots += rounded
            end += e
        if page_ids:
            finish()
        return cls(end, page_size, tuple(groups))

    def attend(self, q_nope, q_rope, cache, topk, group, sparse_kernel, scale, d_v):
        width, rank = group.world_size, group.rank_in_group
        assert width == 4 and 0 < self.live <= q_nope.shape[0]
        assert topk.shape[0] >= self.live and q_rope.shape[:2] == q_nope.shape[:2]
        # See triton_sparse_mla_fwd: the raw FP8-KV kernel casts Q to the KV
        # element type on load. The exchange itself preserves the original Q.
        local = heads_to_rows(torch.cat((q_nope, q_rope), -1), self.live, group)
        local_topk = topk[rank : self.live : width]
        out = local.new_empty((*local.shape[:2], d_v), dtype=torch.bfloat16)
        size = self.page_size
        # Do not numerically convert/dequantize KV (including checkpoint K scales).
        # The static pool has a full padding page; the tail of an allocated last
        # page is addressable, but no causal top-k row refers to its unused slots.
        raw = cache.view(torch.uint8)
        source = raw.view(-1, size, *raw.shape[1:])
        for chunk in self.groups:
            pages = chunk.pages
            n = pages.numel()
            sent = source.index_select(0, pages)
            wire = sent.new_empty((width * n, *sent.shape[1:]))
            # Even a rank with no query in this group contributes its KV.
            group.all_gather_into_tensor(wire, sent)
            lo, hi = (_per_rank(v, rank, width) for v in (chunk.start, chunk.end))
            if lo != hi:
                widened = local_topk[lo:hi]
                page = torch.div(widened, width * size, rounding_mode="floor")
                compact = torch.searchsorted(pages, page.contiguous(), out_int32=True)
                # Only request slots are legal. Never pass an out-of-table
                # positive ID to the raw device kernel (or alias a later page).
                compact.clamp_max_(n - 1)
                valid = (widened >= 0) & (pages[compact] == page)
                slots = (
                    (widened % width) * (n * size)
                    + compact * size
                    + (widened // width) % size
                )
                slots.masked_fill_(~valid, -1)
                gathered = wire.view(-1, *raw.shape[1:]).view(cache.dtype)
                out[lo:hi] = sparse_kernel(
                    q_nope=local[lo:hi, :, :d_v],
                    q_rope=local[lo:hi, :, d_v:],
                    kv=gathered,
                    indices=slots.unsqueeze(1),
                    sm_scale=scale,
                    d_v=d_v,
                ).squeeze(0)
                del gathered
            del wire, sent
        return rows_to_heads(out, self.live, q_nope.shape[0], group)
