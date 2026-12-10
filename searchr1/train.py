"""Train Search-R1 with GRPO.

    python -m searchr1.train --config configs/baseline.yaml --seed 0
    python -m searchr1.train --config configs/baseline.yaml --max-steps 3   # shakedown
    python -m searchr1.train --config configs/baseline.yaml lr=5e-6 out_dir=runs/lr5e-6
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import time

import torch

from .config import Config, load_config, parse_overrides
from .data import load_examples, read_jsonl
from .em import exact_match
from .grpo import grpo_step
from .modeling import free_memory, load_policy, load_reference, load_tokenizer, pick_device, save_checkpoint
from .prompts import SEARCH_R1_TEMPLATE
from .retriever import BM25Retriever
from .rewards import compute_reward
from .rollout import HFGenerator, Trajectory, run_rollouts


def make_scheduler(optimizer, cfg: Config):
    """Linear warm-up over the first `warmup_ratio` of all updates, then constant."""
    total = cfg.steps * cfg.minibatches_per_step
    warmup = int(cfg.warmup_ratio * total)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: min(1.0, (update + 1) / warmup) if warmup > 0 else 1.0
    )


# A group is uniform when every rollout received the same reward. EM is 0 or
# 1 and the search-cost rewards are multiples of lambda, so this only has to
# ignore floating-point noise.
_UNIFORM_REWARD = 1e-6


def select_mixed_groups(rewards: list[float], group_size: int, limit: int) -> list[int]:
    """Indices of the rollouts in the first `limit` groups whose rewards differ.

    Groups are consecutive blocks of `group_size`, in the order the questions
    were sampled. A group where every reward is equal has GRPO advantage 0
    (all right, all wrong, or the same search cost), so it is left out.
    `limit` counts groups, not rollouts. DAPO calls this dynamic sampling.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if len(rewards) % group_size:
        raise ValueError(f"{len(rewards)} rewards do not form groups of {group_size}")
    chosen: list[int] = []
    kept = 0
    for start in range(0, len(rewards), group_size):
        group = rewards[start : start + group_size]
        if max(group) - min(group) <= _UNIFORM_REWARD:
            continue
        chosen.extend(range(start, start + group_size))
        kept += 1
        if kept >= limit:
            break
    return chosen


def _no_signal_update() -> dict:
    """Log line for a step that kept no group. Same keys as grpo_step."""
    return {
        "loss": 0.0,
        "pg_loss": 0.0,
        "kl": 0.0,
        "clip_frac": 0.0,
        "grad_norm": 0.0,
        "ratio_dev_first": 0.0,
        "ratio_dev_last": 0.0,
        "loss_tokens": 0,
        "microbatches": 0,
        "skipped_updates": 0,
        "adv_nonzero_groups": 0,
    }


def rollout_stats(trajs: list[Trajectory], ems: list[float], rewards: list[float]) -> dict:
    n = len(trajs)
    return {
        "reward": sum(rewards) / n,
        "em": sum(ems) / n,
        "searches": sum(t.n_search for t in trajs) / n,
        "search_rate": sum(t.n_search > 0 for t in trajs) / n,
        "invalid_actions": sum(t.n_invalid for t in trajs) / n,
        "answered_rate": sum(t.answer is not None for t in trajs) / n,
        "overflow_rate": sum(t.stop_reason == "overflow" for t in trajs) / n,
        "model_tokens": sum(t.model_token_count() for t in trajs) / n,
        "seq_tokens": sum(len(t.input_ids()) for t in trajs) / n,
    }


def dump_rollouts(path: str, tokenizer, trajs: list[Trajectory], rewards: list[float], limit: int = 5) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for t, r in list(zip(trajs, rewards))[:limit]:
            f.write(f"### question: {t.example.question}\n")
            f.write(f"### gold: {t.example.answers} | predicted: {t.answer!r} | reward: {r} "
                    f"| searches: {t.n_search} | type: {t.example.qtype} | stop: {t.stop_reason}\n")
            for seg in t.segments:
                tag = "MODEL" if seg.is_model else "ENV (masked)"
                f.write(f"--- {tag} ---\n{tokenizer.decode(seg.ids, skip_special_tokens=False)}\n")
            f.write("\n" + "=" * 80 + "\n\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out-dir")
    ap.add_argument("--max-steps", type=int, help="stop early (shakedown); the lr schedule is unchanged")
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args(argv)

    overrides = parse_overrides(args.overrides)
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.out_dir:
        overrides["out_dir"] = args.out_dir
    cfg = load_config(args.config, overrides)
    n_steps = min(cfg.steps, args.max_steps) if args.max_steps else cfg.steps

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = pick_device(cfg.device)

    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump({**dataclasses.asdict(cfg), "resolved_device": str(device), "n_steps": n_steps,
                   "torch": torch.__version__}, f, indent=2)
    sampled = f" sample={cfg.sample_questions}" if cfg.sample_questions else ""
    print(f"device={device} out_dir={cfg.out_dir} steps={n_steps} "
          f"batch={cfg.questions_per_step}x{cfg.group_size}{sampled}", flush=True)

    tokenizer = load_tokenizer(cfg.model_name)
    model = load_policy(cfg.model_name, device)
    ref_model = load_reference(cfg.model_name, device) if cfg.beta > 0 else None
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    retriever = BM25Retriever(read_jsonl(os.path.join(cfg.data_dir, "corpus.jsonl")), cfg.max_passage_words)
    examples = load_examples(os.path.join(cfg.data_dir, "train.jsonl"))
    order = list(range(len(examples)))
    rng.shuffle(order)  # question order depends on the run seed; the subset does not

    generator = HFGenerator(model, tokenizer, cfg)
    # foreach=False: the batched implementation makes model-sized temporaries in step().
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, foreach=False)
    scheduler = make_scheduler(optimizer, cfg)

    log_path = os.path.join(cfg.out_dir, "log.jsonl")
    open(log_path, "w").close()
    # sample_questions=0 is the paper's batch: one group per training slot.
    n_sample = cfg.sample_questions or cfg.questions_per_step
    for step in range(1, n_steps + 1):
        start = (step - 1) * n_sample
        questions = [examples[order[(start + i) % len(order)]] for i in range(n_sample)]
        batch = [q for q in questions for _ in range(cfg.group_size)]  # G rollouts per question

        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        trajs = run_rollouts(generator, tokenizer, retriever, batch, SEARCH_R1_TEMPLATE, cfg, sample=True)
        ems = [exact_match(t.answer, t.example.answers) for t in trajs]
        rewards = [compute_reward(cfg.reward, em, t.n_search, cfg.reward_lambda) for em, t in zip(ems, trajs)]
        t1 = time.time()

        # Drop groups whose rewards all match. Their GRPO advantage is 0, so
        # they would not move the weights. Keep the first questions_per_step
        # groups that disagree. em and searches below stay on every sampled
        # rollout, so they compare with an unfiltered run at the same step.
        n_groups = len(rewards) // cfg.group_size
        mixed = select_mixed_groups(rewards, cfg.group_size, n_groups)
        if cfg.sample_questions:
            keep = mixed[: cfg.questions_per_step * cfg.group_size]
            train_trajs = [trajs[i] for i in keep]
            train_rewards = [rewards[i] for i in keep]
        else:
            train_trajs, train_rewards = trajs, rewards

        free_memory(device)
        if device.type == "cuda":
            rollout_mem = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        lr = scheduler.get_last_lr()[0]
        if train_trajs:
            update = grpo_step(model, ref_model, optimizer, scheduler, train_trajs, train_rewards, cfg, rng, pad_id)
        else:
            for _ in range(cfg.minibatches_per_step):
                scheduler.step()
            update = _no_signal_update()
        free_memory(device)
        t2 = time.time()

        record = {"step": step, **rollout_stats(trajs, ems, rewards), **update, "lr": lr,
                  "sampled_questions": n_sample,
                  "mixed_groups": len(mixed) // cfg.group_size,
                  "trained_groups": len(train_trajs) // cfg.group_size,
                  "rollout_s": round(t1 - t0, 1), "update_s": round(t2 - t1, 1)}
        if device.type == "cuda":
            update_mem = torch.cuda.max_memory_allocated()
            record["rollout_mem_gb"] = round(rollout_mem / 2**30, 2)
            record["update_mem_gb"] = round(update_mem / 2**30, 2)
            record["gpu_mem_gb"] = round(max(rollout_mem, update_mem) / 2**30, 2)
            record["gpu_total_gb"] = round(torch.cuda.get_device_properties(device).total_memory / 2**30, 2)
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"step {step:4d} reward {record['reward']:.3f} searches {record['searches']:.2f} "
              f"answered {record['answered_rate']:.2f} tokens {record['model_tokens']:.0f} "
              f"mixed {record['mixed_groups']}/{record['sampled_questions']} "
              f"trained {record['trained_groups']} "
              f"loss {record['loss']:+.4f} kl {record['kl']:.2e} "
              f"rollout {record['rollout_s']}s update {record['update_s']}s", flush=True)

        if step == 1 or step % cfg.log_rollouts_every == 0:
            dump_rollouts(os.path.join(cfg.out_dir, "rollouts", f"step_{step:04d}.txt"), tokenizer, trajs, rewards)
        if step % cfg.ckpt_every == 0 or step == n_steps:
            save_checkpoint(model, tokenizer, os.path.join(cfg.out_dir, "ckpt", f"step_{step:04d}"))


if __name__ == "__main__":
    main()
