"""AdamW parameter-group builder (zero WD on norms, biases, embeddings, A_log, D) and FLOP-indexed cosine LR."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def build_adamw(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Create AdamW separating decayed matrix weights from zero-WD biases/norms/embeddings/SSM params."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or param.data_ptr() in seen:
            continue
        seen.add(param.data_ptr())
        is_no_decay = (
            getattr(param, "_no_weight_decay", False)
            or param.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "emb" in name.lower()
            or "A_log" in name
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=eps)


def compute_flop_cosine_lr(
    flops_done: float,
    target_flops: float,
    max_lr: float,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.10,
) -> float:
    """Linear warmup over warmup_frac of target_flops, then cosine decay to min_lr_ratio * max_lr."""
    if target_flops <= 0:
        return max_lr
    progress = min(max(flops_done / target_flops, 0.0), 1.0)
    if warmup_frac > 0.0 and progress < warmup_frac:
        return max_lr * (progress / warmup_frac)
    decay_span = max(1.0 - warmup_frac, 1e-12)
    decay_progress = min(max((progress - warmup_frac) / decay_span, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
