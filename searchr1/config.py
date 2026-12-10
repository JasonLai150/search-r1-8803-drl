"""Run configuration: one YAML file plus key=value overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import yaml


@dataclass
class Config:
    # Model and paths
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    data_dir: str = "data"
    out_dir: str = "runs/baseline"
    device: str = "auto"  # auto | cuda | mps | cpu
    seed: int = 0

    # Training budget
    steps: int = 150
    questions_per_step: int = 32
    # 0 updates on every group. A larger number (48) rolls out that many
    # questions and keeps the first questions_per_step groups whose rewards
    # are not all equal. DAPO calls this dynamic sampling.
    sample_questions: int = 0
    group_size: int = 5  # G: rollouts per question
    minibatches_per_step: int = 2  # optimizer steps per rollout batch

    # Optimizer (paper values)
    lr: float = 1e-6
    warmup_ratio: float = 0.285
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # GRPO (paper values)
    clip_eps: float = 0.2
    beta: float = 0.001  # KL coefficient
    mask_retrieved: bool = True  # the paper's retrieved-token loss mask
    reward: str = "em"  # em | cost | flat (see rewards.py)
    reward_lambda: float = 0.1  # search-cost weight for cost and flat

    # Rollout
    top_k: int = 3  # passages per search
    max_search_actions: int = 4  # actions in which a search is allowed
    max_new_tokens_per_turn: int = 256
    max_seq_len: int = 4096
    max_passage_words: int = 150

    # Memory
    token_budget: int = 8192  # padded tokens per training micro-batch
    gen_batch_size: int = 160  # most sequences per generate() call
    gen_token_budget: int = 160_000  # most padded tokens (context + new) per generate() call

    # Logging
    ckpt_every: int = 50
    log_rollouts_every: int = 10


_FIELDS = {f.name: f for f in dataclasses.fields(Config)}


def _coerce(name: str, value):
    """Cast a YAML or command-line value to the field's declared type."""
    default = _FIELDS[name].default
    if isinstance(value, str) and not isinstance(default, str):
        value = yaml.safe_load(value)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true or false, got {value!r}")
        return value
    if isinstance(default, float):
        return float(value)
    if isinstance(default, int):
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"{name} must be an integer, got {value!r}")
        return int(value)
    return str(value)


def load_config(path: str | None, overrides: dict | None = None) -> Config:
    values: dict = {}
    if path:
        with open(path) as f:
            values.update(yaml.safe_load(f) or {})
    values.update(overrides or {})
    unknown = sorted(set(values) - set(_FIELDS))
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    return Config(**{k: _coerce(k, v) for k, v in values.items()})


def parse_overrides(pairs: list[str]) -> dict:
    """['lr=5e-6', 'beta=0'] -> {'lr': '5e-6', 'beta': '0'}"""
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must look like key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = value.strip()
    return out
