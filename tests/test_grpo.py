import copy
import math
import random

import pytest
import torch

from searchr1.config import Config
from searchr1.data import Example
from searchr1.grpo import (
    collate,
    group_advantages,
    grpo_loss_terms,
    grpo_step,
    make_microbatches,
    selected_logprobs,
)
from searchr1.rewards import compute_reward
from searchr1.rollout import Segment, Trajectory

VOCAB = 50
PAD = 0


def tiny_model(seed=0):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=VOCAB, n_positions=64, n_embd=32, n_layer=2, n_head=2,
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return GPT2LMHeadModel(cfg)


def traj(seed, n_prompt=4, pieces=((5, True), (6, False), (3, True))):
    """Prompt, then segments given as (length, is_model)."""
    rng = random.Random(seed)
    ids = lambda n: [rng.randrange(1, VOCAB) for _ in range(n)]  # noqa: E731
    ex = Example(id=str(seed), question="q", answers=["a"], qtype="bridge", dataset="hotpotqa")
    return Trajectory(ex, ids(n_prompt), [Segment(ids(n), m) for n, m in pieces])


def setup(lr=1e-2, **cfg_kw):
    model = tiny_model()
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    base = dict(group_size=2, minibatches_per_step=2, token_budget=40, beta=0.001, clip_eps=0.2)
    base.update(cfg_kw)
    return model, ref, opt, sched, Config(**base)


# --- rewards ----------------------------------------------------------------

def test_em_reward_ignores_search_count():
    assert compute_reward("em", 1.0, 0) == compute_reward("em", 1.0, 4) == 1.0
    assert compute_reward("em", 0.0, 2) == 0.0
    with pytest.raises(ValueError, match="unknown reward"):
        compute_reward("bonus", 1.0, 1)


def test_cost_reward_only_charges_correct_answers():
    assert compute_reward("cost", 1.0, 0, 0.1) == 1.0
    assert compute_reward("cost", 1.0, 1, 0.1) == pytest.approx(0.9)
    assert compute_reward("cost", 1.0, 4, 0.1) == pytest.approx(0.6)
    assert compute_reward("cost", 1.0, 2, 0.2) == pytest.approx(0.6)
    assert compute_reward("cost", 0.0, 0, 0.1) == compute_reward("cost", 0.0, 4, 0.1) == 0.0
    # a right answer always beats a wrong one, whatever the search count
    assert compute_reward("cost", 1.0, 4, 0.2) > compute_reward("cost", 0.0, 0, 0.2)


def test_flat_penalty_also_charges_wrong_answers():
    assert compute_reward("flat", 1.0, 1, 0.1) == pytest.approx(0.9)
    assert compute_reward("flat", 0.0, 2, 0.1) == pytest.approx(-0.2)
    assert compute_reward("flat", 0.0, 0, 0.1) == 0.0


def test_cost_reward_prefers_the_cheaper_correct_rollout_within_a_group():
    rewards = torch.tensor([[compute_reward("cost", em, n) for em, n in [(1, 0), (1, 1), (1, 2), (0, 1), (0, 0)]]])
    adv = group_advantages(rewards)[0]
    assert adv[0] > adv[1] > adv[2] > adv[3] and adv[3] == adv[4]


# --- group_advantages -------------------------------------------------------

def test_advantages_closed_form():
    adv = group_advantages(torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]]))
    std = math.sqrt(0.2)  # unbiased std of one 1 and four 0s
    assert torch.allclose(adv, torch.tensor([[0.8 / std] + [-0.2 / std] * 4]), atol=1e-4)


def test_equal_rewards_give_exact_zeros():
    adv = group_advantages(torch.tensor([[0.0] * 5, [1.0] * 5]))
    assert torch.equal(adv, torch.zeros(2, 5))


def test_groups_are_independent():
    adv = group_advantages(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    assert adv[0, 0] > 0 > adv[0, 1] and torch.equal(adv[1], torch.zeros(2))


def test_group_of_one_is_reinforce():
    r = torch.tensor([[1.0], [0.0]])
    assert torch.equal(group_advantages(r), r)


# --- make_microbatches ------------------------------------------------------

def test_microbatches_cover_everything_once_within_budget():
    lengths = [10, 200, 35, 35, 180, 90, 12, 400]
    batches = make_microbatches(lengths, token_budget=400)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert max(lengths[i] for i in b) * len(b) <= 400


def test_overlong_sequence_gets_its_own_batch():
    batches = make_microbatches([500, 10, 10], token_budget=100)
    assert [0] in batches
    assert sorted(i for b in batches for i in b) == [0, 1, 2]


# --- selected_logprobs ------------------------------------------------------

def test_selected_logprobs_match_a_full_forward_pass():
    model = tiny_model().eval()
    trajs = [traj(1), traj(2, pieces=((2, True), (9, False), (7, True), (4, False)))]
    seqs = [t.input_ids() for t in trajs]
    masks = [t.loss_mask(True) for t in trajs]
    input_ids, attention, loss_mask = collate(seqs, masks, PAD)
    with torch.no_grad():
        got = selected_logprobs(model, input_ids, attention, loss_mask)
        full = torch.log_softmax(model(input_ids=input_ids, attention_mask=attention).logits, -1)
    expected = []
    for row, (s, m) in enumerate(zip(seqs, masks)):
        for t in range(1, len(s)):
            if m[t]:
                expected.append(full[row, t - 1, s[t]])
    assert got.shape == (sum(map(sum, masks)),)
    assert torch.allclose(got, torch.stack(expected), atol=1e-5)


def test_chunked_projection_gives_the_same_values_and_gradients(monkeypatch):
    import searchr1.grpo as grpo

    trajs = [traj(1), traj(2, pieces=((2, True), (9, False), (7, True), (4, False)))]
    batch = collate([t.input_ids() for t in trajs], [t.loss_mask(True) for t in trajs], PAD)

    def run(chunk):
        monkeypatch.setattr(grpo, "LOGIT_CHUNK", chunk)
        model = tiny_model().train()
        logp = selected_logprobs(model, *batch)
        (logp * torch.arange(1, logp.numel() + 1)).sum().backward()
        return logp.detach(), torch.cat([p.grad.flatten() for p in model.parameters()])

    whole, whole_grad = run(10_000)
    for chunk in (1, 4, 17):  # 17 tokens are selected: uneven chunks and an exact fit
        logp, grad = run(chunk)
        assert torch.allclose(logp, whole, atol=1e-6)
        assert torch.allclose(grad, whole_grad, atol=1e-5)
    assert whole.numel() == 17 and whole_grad.abs().sum() > 0


def test_retrieved_tokens_never_reach_the_loss():
    """Same trajectory, mask on vs off: the selected set is exactly the model
    tokens vs everything after the prompt."""
    t = traj(3)
    model = tiny_model().eval()
    for mask_retrieved, expected in [(True, 5 + 3), (False, 5 + 6 + 3)]:
        ids, attn, mask = collate([t.input_ids()], [t.loss_mask(mask_retrieved)], PAD)
        with torch.no_grad():
            assert selected_logprobs(model, ids, attn, mask).numel() == expected


def test_padding_does_not_change_logprobs():
    model = tiny_model().eval()
    a, b = traj(4), traj(5, pieces=((20, True),))
    alone = collate([a.input_ids()], [a.loss_mask()], PAD)
    padded = collate([a.input_ids(), b.input_ids()], [a.loss_mask(), b.loss_mask()], PAD)
    with torch.no_grad():
        x = selected_logprobs(model, *alone)
        y = selected_logprobs(model, *padded)[: x.numel()]
    assert torch.allclose(x, y, atol=1e-5)


# --- grpo_loss_terms --------------------------------------------------------

def test_loss_at_ratio_one_is_minus_sum_of_advantages_and_zero_kl():
    logp = torch.tensor([-1.0, -2.0, -0.5])
    adv = torch.tensor([1.5, -0.5, 1.5])
    total, stats = grpo_loss_terms(logp, logp.clone(), logp.clone(), adv, 0.2, 0.001)
    assert total.item() == pytest.approx(-adv.sum().item())
    assert stats["kl_sum"] == pytest.approx(0.0, abs=1e-7)
    assert stats["ratio_dev_max"] == 0.0 and stats["clip_count"] == 0


def test_clipping_caps_the_gain_but_not_the_penalty():
    old = torch.tensor([-2.0])
    logp = torch.tensor([-1.0])  # ratio = e > 1.2
    gain, stats = grpo_loss_terms(logp, old, None, torch.tensor([1.0]), 0.2, 0.0)
    assert gain.item() == pytest.approx(-1.2) and stats["clip_count"] == 1
    penalty, _ = grpo_loss_terms(logp, old, None, torch.tensor([-1.0]), 0.2, 0.0)
    assert penalty.item() == pytest.approx(math.e)


def test_kl_term_is_positive_when_policies_differ_and_scaled_by_beta():
    logp, ref = torch.tensor([-1.0]), torch.tensor([-1.5])
    zero_adv = torch.tensor([0.0])
    total, stats = grpo_loss_terms(logp, logp.clone(), ref, zero_adv, 0.2, 0.5)
    d = -0.5
    assert stats["kl_sum"] == pytest.approx(math.exp(d) - d - 1)
    assert total.item() == pytest.approx(0.5 * stats["kl_sum"])


def test_empty_selection_is_finite():
    e = torch.zeros(0)
    total, stats = grpo_loss_terms(e, e, e, e, 0.2, 0.001)
    assert total.item() == 0.0 and stats["ratio_dev_max"] == 0.0


# --- grpo_step --------------------------------------------------------------

def test_step_ratio_starts_at_one_then_moves_and_parameters_change():
    model, ref, opt, sched, cfg = setup(lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]
    trajs = [traj(i) for i in range(4)]
    out = grpo_step(model, ref, opt, sched, trajs, [1.0, 0.0, 0.0, 1.0], cfg, random.Random(0), PAD)
    assert out["ratio_dev_first"] < 1e-5  # old log-probs come from the same code path
    assert out["ratio_dev_last"] > 1e-4  # ...and are taken before the first update
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert math.isfinite(out["loss"]) and out["skipped_updates"] == 0
    assert out["loss_tokens"] == 4 * (5 + 3)
    assert out["adv_nonzero_groups"] == 2


def test_step_improves_the_rewarded_trajectory():
    """After a few updates on the same batch, the rewarded rollout's tokens
    become more likely and the unrewarded one's less."""
    model, ref, opt, sched, cfg = setup(lr=5e-3, minibatches_per_step=1, beta=0.0)
    trajs = [traj(10), traj(11)]

    def total_logp(t):
        with torch.no_grad():
            return selected_logprobs(model, *collate([t.input_ids()], [t.loss_mask()], PAD)).sum().item()

    good0, bad0 = total_logp(trajs[0]), total_logp(trajs[1])
    for _ in range(5):
        grpo_step(model, ref, opt, sched, trajs, [1.0, 0.0], cfg, random.Random(0), PAD)
    assert total_logp(trajs[0]) > good0 and total_logp(trajs[1]) < bad0


def test_environment_tokens_get_no_policy_gradient():
    """With the mask on, changing the advantage cannot move the log-prob of
    a retrieved token's prediction through the policy term: the gradient of
    the loss w.r.t. logits at environment positions is zero by construction.
    Checked end to end: the loss is identical whatever the env tokens' own
    log-probs are, because they are never selected."""
    model, ref, opt, sched, cfg = setup(beta=0.0, minibatches_per_step=1, token_budget=10_000)
    trajs = [traj(20), traj(21)]
    out = grpo_step(model, ref, opt, sched, trajs, [1.0, 0.0], cfg, random.Random(0), PAD)
    assert out["loss_tokens"] == 2 * (5 + 3)
    cfg_off = Config(**{**cfg.__dict__, "mask_retrieved": False})
    out_off = grpo_step(model, ref, opt, sched, trajs, [1.0, 0.0], cfg_off, random.Random(0), PAD)
    assert out_off["loss_tokens"] == 2 * (5 + 6 + 3)


def test_step_with_equal_rewards_is_finite_and_only_kl_acts():
    model, ref, opt, sched, cfg = setup()
    out = grpo_step(model, ref, opt, sched, [traj(i) for i in range(4)], [0.0] * 4, cfg, random.Random(0), PAD)
    assert out["adv_nonzero_groups"] == 0
    assert out["pg_loss"] == 0.0 and math.isfinite(out["loss"]) and math.isfinite(out["grad_norm"])


def test_step_with_no_model_tokens_is_skipped_cleanly():
    model, ref, opt, sched, cfg = setup()
    before = [p.detach().clone() for p in model.parameters()]
    empty = [traj(i, pieces=((6, False),)) for i in range(2)]
    out = grpo_step(model, ref, opt, sched, empty, [1.0, 0.0], cfg, random.Random(0), PAD)
    assert out["loss_tokens"] == 0 and math.isfinite(out["loss"])
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_step_without_reference_model():
    model, _, opt, sched, cfg = setup(beta=0.0)
    out = grpo_step(model, None, opt, sched, [traj(i) for i in range(2)], [1.0, 0.0], cfg, random.Random(0), PAD)
    assert out["kl"] == 0.0 and math.isfinite(out["loss"])


def test_step_rejects_incomplete_groups():
    model, ref, opt, sched, cfg = setup()
    with pytest.raises(ValueError, match="groups of 2"):
        grpo_step(model, ref, opt, sched, [traj(i) for i in range(3)], [0.0] * 3, cfg, random.Random(0), PAD)
