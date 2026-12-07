"""GRPO update with retrieved-token masking (paper Eq. 3).

The loss mask from `Trajectory.loss_mask` is applied here, once, in
`selected_logprobs`: only masked-in tokens ever reach the output head, so
neither the policy term nor the KL term can see a retrieved token.
"""
from __future__ import annotations

import math
import random

import torch
from torch.utils.checkpoint import checkpoint

from .modeling import autocast_ctx

LOGIT_CHUNK = 1024  # selected tokens per vocabulary projection


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """rewards: [n_groups, G] -> advantages of the same shape.

    (r - group mean) / (group std + eps). A group whose rewards are all equal
    gets exactly zero. With G = 1 there is no group to compare against and
    the raw reward is used (plain REINFORCE).
    """
    if rewards.shape[1] == 1:
        return rewards.clone()
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)
    return (rewards - mean) / (std + eps)


def make_microbatches(lengths: list[int], token_budget: int) -> list[list[int]]:
    """Pack sequences of similar length so that padded size (longest length
    x count) stays within the token budget. A sequence longer than the
    budget gets a batch of its own."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    for i in order:
        if batches and (len(batches[-1]) + 1) * lengths[batches[-1][0]] <= token_budget:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def collate(seqs: list[list[int]], masks: list[list[int]], pad_id: int):
    """Right-pad to a batch: input_ids, attention_mask, loss_mask (all [B, T])."""
    width = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(seqs), width), dtype=torch.long)
    loss_mask = torch.zeros((len(seqs), width), dtype=torch.bool)
    for row, (s, m) in enumerate(zip(seqs, masks)):
        input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
        attention[row, : len(s)] = 1
        loss_mask[row, : len(m)] = torch.tensor(m, dtype=torch.bool)
    return input_ids, attention, loss_mask


def selected_logprobs(model, input_ids, attention_mask, loss_mask) -> torch.Tensor:
    """log pi(token | prefix) for every token with loss_mask == 1, in
    row-major order. Shape [number of selected tokens].

    Token t is predicted from the hidden state at t-1. The vocabulary
    projection is where most of the memory would go (tokens x 152k logits),
    so it is applied at the selected positions only, LOGIT_CHUNK tokens at a
    time, and recomputed in the backward pass instead of being kept.
    """
    hidden = model.base_model(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    ).last_hidden_state
    select = loss_mask[:, 1:].bool()
    picked = hidden[:, :-1][select]
    targets = input_ids[:, 1:][select]
    head = model.get_output_embeddings()
    chunks = []
    for start in range(0, picked.shape[0], LOGIT_CHUNK):
        h, t = picked[start : start + LOGIT_CHUNK], targets[start : start + LOGIT_CHUNK]
        if h.requires_grad:
            chunks.append(checkpoint(_token_logprobs, head, h, t, use_reentrant=False))
        else:
            chunks.append(_token_logprobs(head, h, t))
    if not chunks:
        return picked.new_zeros((0,), dtype=torch.float32)
    return torch.cat(chunks)


def _token_logprobs(head, hidden, targets) -> torch.Tensor:
    logits = head(hidden).float()
    return torch.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)


def grpo_loss_terms(logp, old_logp, ref_logp, adv, clip_eps: float, beta: float):
    """Summed loss over the given tokens, plus sums for logging.

    Policy term: -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A).
    KL term: beta * KL(pi_theta || pi_ref), estimated on the sampled tokens
    with the low-variance form exp(d) - d - 1, d = ref_logp - logp (as verl).
    """
    ratio = torch.exp(logp - old_logp)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg = -torch.minimum(ratio * adv, clipped * adv)
    if ref_logp is None or beta == 0.0:
        kl = torch.zeros_like(pg)
    else:
        d = ref_logp - logp
        kl = torch.clamp(torch.exp(d) - d - 1.0, -10.0, 10.0)
    total = (pg + beta * kl).sum()
    with torch.no_grad():
        dev = (ratio - 1.0).abs()
        stats = {
            "pg_sum": pg.sum().item(),
            "kl_sum": kl.sum().item(),
            "clip_count": (dev > clip_eps).sum().item(),
            "ratio_dev_max": dev.max().item() if dev.numel() else 0.0,
        }
    return total, stats


def grpo_step(model, ref_model, optimizer, scheduler, trajs, rewards: list[float], cfg,
              rng: random.Random, pad_id: int) -> dict:
    """One training step on a batch of rollouts: `minibatches_per_step`
    optimizer updates, each over a random share of the trajectories.

    `trajs` and `rewards` are ordered group by group (G consecutive entries
    per question).
    """
    device = next(model.parameters()).device
    G = cfg.group_size
    if len(trajs) % G or len(trajs) != len(rewards):
        raise ValueError(f"{len(trajs)} trajectories / {len(rewards)} rewards do not form groups of {G}")
    adv = group_advantages(torch.tensor(rewards, dtype=torch.float32).view(-1, G)).view(-1)
    seqs = [t.input_ids() for t in trajs]
    masks = [t.loss_mask(cfg.mask_retrieved) for t in trajs]
    use_kl = ref_model is not None and cfg.beta > 0.0

    order = list(range(len(trajs)))
    rng.shuffle(order)
    k = max(1, min(cfg.minibatches_per_step, len(order)))
    minibatches = [order[i::k] for i in range(k)]

    model.train()

    # Pass 1, before any update: log-probs of every trajectory under the
    # policy that generated the rollouts (pi_old) and under the frozen
    # reference. Same function, same micro-batches and same precision as the
    # update pass, so the ratio is exactly 1 until the weights move.
    prepared = []
    for mb in minibatches:
        batches = []
        for group in make_microbatches([len(seqs[i]) for i in mb], cfg.token_budget):
            idx = [mb[j] for j in group]
            input_ids, attention, loss_mask = collate([seqs[i] for i in idx], [masks[i] for i in idx], pad_id)
            select = loss_mask[:, 1:]
            adv_tokens = adv[idx][:, None].expand_as(select)[select]
            batches.append((input_ids, attention, loss_mask, adv_tokens))
        old, ref = [], []
        with torch.no_grad(), autocast_ctx(device):
            for input_ids, attention, loss_mask, _ in batches:
                args = (input_ids.to(device), attention.to(device), loss_mask.to(device))
                old.append(selected_logprobs(model, *args))
                ref.append(selected_logprobs(ref_model, *args) if use_kl else None)
        prepared.append((batches, old, ref))

    # Pass 2: one optimizer update per minibatch.
    per_mb = []
    for mb, (batches, old, ref) in zip(minibatches, prepared):
        n_tokens = sum(sum(masks[i][1:]) for i in mb)
        optimizer.zero_grad(set_to_none=True)
        sums = {"pg_sum": 0.0, "kl_sum": 0.0, "clip_count": 0.0, "ratio_dev_max": 0.0}
        for (input_ids, attention, loss_mask, adv_tokens), old_lp, ref_lp in zip(batches, old, ref):
            if old_lp.numel() == 0:
                continue
            with autocast_ctx(device):
                logp = selected_logprobs(model, input_ids.to(device), attention.to(device), loss_mask.to(device))
            total, stats = grpo_loss_terms(logp, old_lp, ref_lp, adv_tokens.to(device), cfg.clip_eps, cfg.beta)
            (total / n_tokens).backward()
            for key in ("pg_sum", "kl_sum", "clip_count"):
                sums[key] += stats[key]
            sums["ratio_dev_max"] = max(sums["ratio_dev_max"], stats["ratio_dev_max"])

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item()
        if n_tokens > 0 and math.isfinite(grad_norm):
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)  # nothing to learn from, or a bad gradient
        scheduler.step()  # the schedule follows rollout steps even when an update is skipped
        denom = max(n_tokens, 1)
        per_mb.append({
            "pg_loss": sums["pg_sum"] / denom,
            "kl": sums["kl_sum"] / denom,
            "clip_frac": sums["clip_count"] / denom,
            "ratio_dev_max": sums["ratio_dev_max"],
            "grad_norm": grad_norm,
            "n_tokens": n_tokens,
            "n_microbatches": len(batches),
            "skipped": not (n_tokens > 0 and math.isfinite(grad_norm)),
        })

    optimizer.zero_grad(set_to_none=True)  # the rollout phase does not need the gradients' memory
    mean = lambda key: sum(m[key] for m in per_mb) / len(per_mb)  # noqa: E731
    return {
        "loss": mean("pg_loss") + cfg.beta * mean("kl"),
        "pg_loss": mean("pg_loss"),
        "kl": mean("kl"),
        "clip_frac": mean("clip_frac"),
        "grad_norm": mean("grad_norm"),
        "ratio_dev_first": per_mb[0]["ratio_dev_max"],  # must be ~0: see above
        "ratio_dev_last": per_mb[-1]["ratio_dev_max"],
        "loss_tokens": sum(m["n_tokens"] for m in per_mb),
        "microbatches": sum(m["n_microbatches"] for m in per_mb),
        "skipped_updates": sum(m["skipped"] for m in per_mb),
        "adv_nonzero_groups": int((adv.view(-1, G).abs().sum(dim=1) > 0).sum().item()),
    }
