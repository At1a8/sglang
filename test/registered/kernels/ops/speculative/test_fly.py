"""FLy verification: the deferrals its torch references make on hand-built steps, the
triton pre-passes against those references, and the FLy accepts of the split and
vocab-shard samplers against the chain rule on the reference draws."""

import math
from functools import partial

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy
from sglang.kernels.ops.speculative.dspark.dspark_accept_split import (
    chain_speculative_sampling_split,
)
from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
    _ACCEPT_STEP,
    _philox,
    accept_sampling_sharded,
)
from sglang.kernels.ops.speculative.fly import (
    FlyGreedyPrepass,
    FlySamplingPrepass,
    compute_fly_entropy,
    compute_fly_entropy_from_probs,
)
from sglang.kernels.ops.speculative.reject_sampling import (
    chain_speculative_sampling_triton,
)
from sglang.srt.speculative.dflash_utils import _get_or_create_chain_verify_buffers
from sglang.srt.speculative.fly_config import FlyConfig
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

VOCAB = 16
GAMMA = 5
NUM_ROWS = GAMMA + 1
TARGETS = [1, 2, 3, 4, 5, 6]
FLY = FlyConfig(window_size=2, entropy_threshold=0.3, entropy_top_k=3)
# The top-3 entropy of an uncertain row of _step (logits 2.0, 1.5 and 0.0).
UNCERTAIN_ENTROPY = 0.8051
TOP_1_AT_ZERO = FlyConfig(window_size=1, entropy_threshold=0.0, entropy_top_k=1)
TOP_1_ABOVE_ZERO = FlyConfig(window_size=1, entropy_threshold=0.3, entropy_top_k=1)


def _step(drafts, uncertain=(), masked=()):
    """One request's verify step. Row i's target argmax is TARGETS[i], peaked (top-3
    entropy ~0) except on the ``uncertain`` rows, where the draft token comes second.
    A ``masked`` row gives its draft token a -inf target logit."""
    logits = torch.zeros(NUM_ROWS, VOCAB)
    logits[torch.arange(NUM_ROWS), torch.tensor(TARGETS)] = 20.0
    for row in uncertain:
        logits[row] = 0.0
        logits[row, TARGETS[row]] = 2.0
        logits[row, drafts[row]] = 1.5
    for row in masked:
        logits[row, drafts[row]] = float("-inf")
    return torch.tensor([[7] + list(drafts)]), logits


def _lens(verify_len):
    return None if verify_len is None else torch.tensor([verify_len])


# drafts, uncertain rows, masked rows, fly, verified rows, accepted drafts.
GREEDY_CASES = {
    # Row 1 is deferred (rows 2 and 3 match); the walk stops at row 4.
    "defers_with_full_window": ([1, 9, 3, 4, 8], [1], [], FLY, None, 4),
    "native_stops_at_rejection": ([1, 9, 3, 4, 8], [1], [], None, None, 1),
    "confident_rejection_is_kept": ([1, 9, 3, 4, 5], [], [], FLY, None, 1),
    "at_threshold_defers": (
        [1, 9, 3, 4, 5],
        [1],
        [],
        FlyConfig(window_size=2, entropy_threshold=UNCERTAIN_ENTROPY - 1e-3),
        None,
        5,
    ),
    "below_threshold_is_kept": (
        [1, 9, 3, 4, 5],
        [1],
        [],
        FlyConfig(window_size=2, entropy_threshold=UNCERTAIN_ENTROPY + 1e-3),
        None,
        1,
    ),
    # Row 3 rejects inside row 1's window, so row 1's own target is the bonus.
    "rejection_in_window_rejects_original": ([1, 9, 3, 8, 5], [1, 3], [], FLY, None, 1),
    # Row 3 has one draft after it, fewer than the window of 2.
    "short_trailing_window_is_kept": ([1, 2, 3, 9, 5], [3], [], FLY, None, 3),
    "window_of_one_fits_the_tail": (
        [1, 2, 3, 9, 5],
        [3],
        [],
        FlyConfig(window_size=1),
        None,
        5,
    ),
    "masked_draft_is_kept": ([1, 9, 3, 4, 5], [1], [1], FLY, None, 1),
    "chained_deferrals": (
        [9, 2, 8, 4, 5],
        [0, 2],
        [],
        FlyConfig(window_size=1),
        None,
        5,
    ),
    # Four verified rows hold three drafts: rows 1 and 2 are row 0's window.
    "window_inside_verified_rows": ([9, 2, 3, 4, 5], [0], [], FLY, 4, 3),
    "window_past_verified_rows_is_kept": ([9, 2, 3, 4, 5], [0], [], FLY, 3, 0),
}


@pytest.mark.parametrize(
    "drafts, uncertain, masked, fly, verify_len, expected",
    GREEDY_CASES.values(),
    ids=GREEDY_CASES.keys(),
)
def test_greedy_accept(drafts, uncertain, masked, fly, verify_len, expected):
    candidates, logits = _step(drafts, uncertain, masked)
    correct_len, bonus, _ = AcceptGreedy.torch(
        candidates=candidates,
        target_logits=logits,
        verify_num_draft_tokens=NUM_ROWS,
        cutoff_verify_lens=_lens(verify_len),
        fly=fly,
    )
    assert (int(correct_len[0]), int(bonus[0])) == (expected, TARGETS[expected])


# drafts, uncertain rows, rows the draft gave q = 0, draws, verified rows, FLy draws.
HALF = [0.5] * GAMMA
SAMPLING_CASES = {
    # p = 0.17 at row 1 fails the 0.5 draw: FLy zeroes it.
    "defers_with_full_window": (
        [1, 9, 3, 4, 5],
        [1],
        [],
        HALF,
        None,
        [0.5, 0.0, 0.5, 0.5, 0.5],
    ),
    "passing_draw_is_left_alone": (
        [1, 9, 3, 4, 5],
        [1],
        [],
        [0.5, 0.125, 0.5, 0.5, 0.5],
        None,
        [0.5, 0.125, 0.5, 0.5, 0.5],
    ),
    "confident_rejection_is_kept": ([1, 9, 3, 4, 5], [], [], HALF, None, HALF),
    "unproposed_draft_is_kept": ([1, 9, 3, 4, 5], [1], [1], HALF, None, HALF),
    "rejection_in_window_rejects_original": (
        [1, 9, 3, 8, 5],
        [1, 3],
        [],
        HALF,
        None,
        HALF,
    ),
    "window_inside_verified_rows": (
        [9, 2, 3, 4, 5],
        [0],
        [],
        HALF,
        4,
        [0.0, 0.5, 0.5, 0.5, 0.5],
    ),
    "window_past_verified_rows_is_kept": ([9, 2, 3, 4, 5], [0], [], HALF, 3, HALF),
}


@pytest.mark.parametrize(
    "drafts, uncertain, unproposed, draws, verify_len, expected",
    SAMPLING_CASES.values(),
    ids=SAMPLING_CASES.keys(),
)
def test_sampling_draws(drafts, uncertain, unproposed, draws, verify_len, expected):
    candidates, logits = _step(drafts, uncertain)
    # A one-hot draft: q = 1 on each draft token, 0 on an unproposed one.
    draft_probs = torch.zeros(1, GAMMA, VOCAB)
    draft_probs[0, torch.arange(GAMMA), torch.tensor(drafts)] = 1.0
    for row in unproposed:
        draft_probs[0, row] = 0.0
        draft_probs[0, row, (drafts[row] + 1) % VOCAB] = 1.0
    fly_draws = FlySamplingPrepass.torch(
        candidates=candidates,
        target_probs=logits.softmax(dim=-1)[None],
        draft_probs=draft_probs,
        uniform_samples=torch.tensor([draws]),
        fly=FLY,
        verify_lens=_lens(verify_len),
    )
    assert fly_draws[0].tolist() == expected


def test_top_k_entropy_definition():
    logits = torch.tensor(
        [
            [2.0, 1.5, 0.0, 0.0],
            [0.0, float("-inf"), 0.0, 0.0],
            [5.0, -1e4, -1e4, -1e4],
        ]
    )
    expected = []
    for row in logits.softmax(dim=-1):
        top = sorted(row.tolist(), reverse=True)[:3]
        top = [p / sum(top) for p in top]
        expected.append(-sum(p * math.log(p) for p in top if p > 0) / math.log(3))
    expected = torch.tensor(expected)
    torch.testing.assert_close(
        compute_fly_entropy(logits, 3), expected, rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        compute_fly_entropy_from_probs(logits.softmax(dim=-1), 3),
        expected,
        rtol=0,
        atol=1e-6,
    )
    assert abs(float(expected[0]) - UNCERTAIN_ENTROPY) < 1e-4
    # The top-3 values (0.8, 0.05, 0.01) and (0.06, 0.02, 0.01), as in vLLM.
    probs = torch.tensor([[0.8, 0.05, 0.01, 0.0], [0.06, 0.02, 0.01, 0.0]])
    torch.testing.assert_close(
        compute_fly_entropy_from_probs(probs, 3),
        torch.tensor([0.2589, 0.7725]),
        rtol=0,
        atol=1e-4,
    )


def _random_greedy_step(bs, num_rows, vocab, generator):
    """Random target rows; the drafts follow the argmax, the runner-up on 30% of the
    rows, and 10% of the draft tokens are masked."""
    rand = partial(torch.rand, device="cuda", generator=generator)
    logits = torch.randn(bs * num_rows, vocab, device="cuda", generator=generator)
    logits *= rand(bs * num_rows, 1) * 6
    top2 = logits.topk(2, dim=-1).indices.view(bs, num_rows, 2)
    runner_up = rand(bs, num_rows - 1) < 0.3
    drafts = torch.where(runner_up, top2[:, :-1, 1], top2[:, :-1, 0])
    masked = rand(bs, num_rows - 1) < 0.1
    rows = torch.arange(bs * num_rows, device="cuda").view(bs, num_rows)[:, :-1]
    logits[rows[masked], drafts[masked]] = float("-inf")
    anchor = torch.zeros(bs, 1, dtype=drafts.dtype, device="cuda")
    return torch.cat([anchor, drafts], dim=1).contiguous(), logits.contiguous()


@pytest.mark.parametrize(
    "bs, num_rows, vocab, fly, ragged, defers",
    [
        (64, 6, 1000, FlyConfig(window_size=2), False, True),
        (64, 6, 1000, FlyConfig(window_size=1), True, True),
        (33, 8, 129280, FlyConfig(window_size=3), True, True),
        (256, 6, 1000, FlyConfig(window_size=4), False, True),
        # A top-k of 1 has entropy 0: it defers at a threshold of 0 only.
        (64, 6, 1000, TOP_1_AT_ZERO, False, True),
        (64, 6, 1000, TOP_1_ABOVE_ZERO, False, False),
    ],
)
def test_greedy_prepass_matches_reference(bs, num_rows, vocab, fly, ragged, defers):
    generator = torch.Generator(device="cuda").manual_seed(0)
    candidates, logits = _random_greedy_step(bs, num_rows, vocab, generator)
    target_predict = logits.argmax(dim=-1)
    kwargs = dict(
        candidates=candidates,
        target_predict=target_predict,
        target_logits=logits,
        fly=fly,
        verify_lens=(
            torch.randint(0, num_rows + 1, (bs,), device="cuda", generator=generator)
            if ragged
            else None
        ),
    )
    actual = FlyGreedyPrepass.triton(**kwargs)
    assert torch.equal(actual, FlyGreedyPrepass.torch(**kwargs))
    assert torch.equal(target_predict, logits.argmax(dim=-1))
    assert bool((actual != target_predict).any()) == defers


def _random_sampling_step(bs, num_rows, vocab, ragged, generator):
    """A sampled verify step: target rows with three strong candidates over a weak
    background, draft logits tracking them, the drafts drawn from the draft
    probabilities at the requests' temperatures, every request verifying at least
    its anchor row."""
    rand = partial(torch.rand, device="cuda", generator=generator)
    randn = partial(torch.randn, device="cuda", generator=generator)
    temperatures = 0.5 + rand(bs)
    target_logits = randn(bs * num_rows, vocab)
    peaks = torch.randint(
        0, vocab, (bs * num_rows, 3), device="cuda", generator=generator
    )
    target_logits.scatter_(1, peaks, 20.0 + 2.0 * randn(bs * num_rows, 3))
    draft_logits = (
        target_logits.view(bs, num_rows, vocab)[:, :-1]
        + randn(bs, num_rows - 1, vocab) * 0.5
    ).contiguous()
    scale = temperatures[:, None, None]
    target_probs = torch.softmax(target_logits.view(bs, num_rows, vocab) / scale, -1)
    draft_probs = torch.softmax(draft_logits / scale, -1)
    drafts = torch.multinomial(
        draft_probs.reshape(-1, vocab), 1, generator=generator
    ).view(bs, num_rows - 1)
    anchor = torch.zeros(bs, 1, dtype=drafts.dtype, device="cuda")
    return dict(
        temperatures=temperatures,
        target_logits=target_logits,
        draft_logits=draft_logits,
        target_probs=target_probs.contiguous(),
        draft_probs=draft_probs.contiguous(),
        candidates=torch.cat([anchor, drafts], dim=1).contiguous(),
        draws=rand(bs, num_rows - 1),
        verify_lens=(
            torch.randint(1, num_rows + 1, (bs,), device="cuda", generator=generator)
            if ragged
            else None
        ),
    )


def _reference_draws(step, draws):
    return FlySamplingPrepass.torch(
        candidates=step["candidates"],
        target_probs=step["target_probs"],
        draft_probs=step["draft_probs"],
        uniform_samples=draws,
        fly=FLY,
        verify_lens=step["verify_lens"],
    )


def _capped(accepted, verify_lens):
    if verify_lens is None:
        return accepted.int()
    return torch.clamp(torch.minimum(accepted, verify_lens - 1), min=0).int()


SAMPLING_SHAPES = pytest.mark.parametrize(
    "bs, num_rows, vocab, ragged",
    [(64, 6, 1000, False), (64, 6, 1000, True), (32, 8, 129280, True)],
)


@SAMPLING_SHAPES
def test_sampling_prepass_matches_reference(bs, num_rows, vocab, ragged):
    generator = torch.Generator(device="cuda").manual_seed(0)
    step = _random_sampling_step(bs, num_rows, vocab, ragged, generator)
    expected = _reference_draws(step, step["draws"])
    actual = FlySamplingPrepass.triton(
        candidates=step["candidates"],
        target_probs=step["target_probs"],
        draft_probs=step["draft_probs"],
        uniform_samples=step["draws"],
        fly=FLY,
        verify_lens=step["verify_lens"],
    )
    assert torch.equal(actual, expected)
    assert bool((expected == 0).any())


@SAMPLING_SHAPES
def test_split_accept_matches_chain_rule(bs, num_rows, vocab, ragged):
    generator = torch.Generator(device="cuda").manual_seed(1)
    step = _random_sampling_step(bs, num_rows, vocab, ragged, generator)
    final = torch.rand(bs, device="cuda", generator=generator)

    def accepted(sampler, **kwargs):
        buffers = _get_or_create_chain_verify_buffers(
            bs=bs, draft_token_num=num_rows, device="cuda"
        )
        retrive_index, next_token, next_sibling, predicts = buffers[:4]
        accept_index, accept_token_num = buffers[4:]
        if sampler is chain_speculative_sampling_triton:
            kwargs.update(
                retrive_next_token=next_token,
                retrive_next_sibling=next_sibling,
                target_probs=step["target_probs"],
                threshold_single=1.0,
                threshold_acc=1.0,
                deterministic=True,
            )
        else:
            kwargs.update(
                target_logits=step["target_logits"], temperatures=step["temperatures"]
            )
        sampler(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=step["candidates"],
            retrive_index=retrive_index,
            uniform_samples_for_final_sampling=final,
            draft_probs=step["draft_probs"],
            **kwargs,
        )
        return _capped(accept_token_num.clone(), step["verify_lens"])

    # The stock chain walk on the reference's draws is the split walk with FLy.
    expected = accepted(
        chain_speculative_sampling_triton,
        uniform_samples=_reference_draws(step, step["draws"]),
    )
    actual = accepted(
        chain_speculative_sampling_split,
        uniform_samples=step["draws"],
        fly=FLY,
        verify_lens=step["verify_lens"],
    )
    native = accepted(chain_speculative_sampling_split, uniform_samples=step["draws"])
    assert torch.equal(actual, expected)
    assert actual.sum().item() > native.sum().item()


@triton.jit
def _philox_draws_kernel(key, offset, out, SLOTS_P2: tl.constexpr):
    """The draws accept_sampling_sharded's accept takes for request b."""
    b = tl.program_id(0)
    slot = tl.arange(0, SLOTS_P2)
    word, _, _, _ = _philox(key, slot, b, _ACCEPT_STEP, offset)
    tl.store(out + b * SLOTS_P2 + slot, tl.uint_to_uniform_float(word))


@SAMPLING_SHAPES
def test_shard_accept_matches_chain_rule(bs, num_rows, vocab, ragged):
    generator = torch.Generator(device="cuda").manual_seed(2)
    key, offset = 1234, torch.tensor([7], dtype=torch.int64, device="cuda")
    step = _random_sampling_step(bs, num_rows, vocab, ragged, generator)
    slots_p2 = triton.next_power_of_2(num_rows)
    draws = torch.empty(bs, slots_p2, device="cuda")
    _philox_draws_kernel[(bs,)](key, offset, draws, slots_p2)
    fly_draws = _reference_draws(step, draws[:, : num_rows - 1].contiguous())
    drafts = step["candidates"][:, 1:, None]
    p = step["target_probs"][:, :-1].gather(-1, drafts)[..., 0]
    q = step["draft_probs"].gather(-1, drafts)[..., 0]
    # Accepted drafts under the chain rule u * q < p on the reference's draws.
    ok = (q > 0) & (q <= 1) & (fly_draws * q < p)
    chain = torch.where(ok.all(dim=1), ok.shape[1], (~ok).int().argmax(dim=1))

    def accepted(fly):
        correct_len, _, _ = accept_sampling_sharded(
            candidates=step["candidates"],
            target_logits=step["target_logits"],
            draft_logits=step["draft_logits"],
            temperatures=step["temperatures"],
            vocab_start=0,
            width=vocab,
            gather_stacked=lambda stats: stats,
            key=key,
            offset=offset,
            verify_lens=step["verify_lens"],
            fly=fly,
        )
        return correct_len.int()

    assert torch.equal(accepted(FLY), _capped(chain, step["verify_lens"]))
    assert accepted(FLY).sum().item() > accepted(None).sum().item()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
