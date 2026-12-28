"""Held-out MLM cross-entropy loss, perplexity, and length-stratified evaluation."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from scaling_study.data.dataloader import PackedBatch


@torch.no_grad()
def evaluate_mlm_batches(
    model: nn.Module,
    batches: Iterable[PackedBatch],
    device: torch.device | str = "cuda",
    use_bf16: bool = True,
) -> dict[str, float]:
    """Compute exact masked-token-weighted MLM cross-entropy loss and perplexity over fixed batches."""
    model.eval()
    dev = torch.device(device)
    amp_enabled = use_bf16 and dev.type in ("cuda", "mps")

    total_nll = 0.0
    total_masked = 0
    for batch in batches:
        b_dev = batch.to(dev)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model.forward_packed(b_dev)  # type: ignore[operator]
            nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                b_dev.labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        total_nll += float(nll.item())
        total_masked += int((b_dev.labels != -100).sum().item())

    mean_loss = total_nll / max(total_masked, 1)
    return {
        "val_loss": round(mean_loss, 6),
        "val_ppl": round(math.exp(min(mean_loss, 50.0)), 6),
        "val_masked_tokens": total_masked,
    }
