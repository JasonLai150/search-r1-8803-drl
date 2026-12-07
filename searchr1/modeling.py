"""Model loading, devices and checkpoints."""
from __future__ import annotations

import contextlib
import gc
import os

import torch


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_ctx(device: torch.device):
    """bf16 autocast on CUDA; full precision elsewhere."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def free_memory(device: torch.device) -> None:
    """Return cached blocks to the allocator between the rollout and update
    phases, whose allocation patterns are very different."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


# transformers swaps some layers for compiled kernels fetched from the Hub
# (on Linux/CUDA, again on every train()/eval() switch). Compute nodes are
# offline, and sampling and the update must use the same code path, so keep
# the plain PyTorch layers.
_PLAIN_TORCH = {"use_kernels": False}


def load_policy(model_name: str, device: torch.device, train: bool = True):
    """The trainable policy. Weights stay fp32: at lr 1e-6 the updates are
    far below bf16 resolution and would be rounded away."""
    from transformers import AutoModelForCausalLM

    dtype = torch.float32 if train else _half_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **_PLAIN_TORCH).to(device)
    if train:
        # Trades compute for memory in the update pass. Renamed in newer
        # transformers releases.
        enable = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
        enable()
    return model


def load_reference(model_name: str, device: torch.device):
    """Frozen copy of the initial model for the KL term."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=_half_dtype(device), **_PLAIN_TORCH).to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _half_dtype(device: torch.device) -> torch.dtype:
    return {"cuda": torch.bfloat16, "mps": torch.float16}.get(device.type, torch.float32)


def save_checkpoint(model, tokenizer, path: str) -> None:
    """Weights only, stored in bf16 (half the size of fp32). Tied tensors
    stay tied so they are written once."""
    os.makedirs(path, exist_ok=True)
    converted: dict[int, torch.Tensor] = {}
    state = {}
    for name, tensor in model.state_dict().items():
        key = tensor.data_ptr()
        if key not in converted:
            t = tensor.detach().cpu()
            converted[key] = t.to(torch.bfloat16) if t.is_floating_point() else t
        state[name] = converted[key]
    model.save_pretrained(path, state_dict=state)
    tokenizer.save_pretrained(path)
