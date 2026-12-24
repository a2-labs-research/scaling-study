"""Exact analytic parameter and FLOP accounting for ESM-2 and Bidirectional Mamba-1."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import yaml
from torch.utils.flop_counter import FlopCounterMode

from scaling_study.data.dataloader import PackedBatch
from scaling_study.models.bimamba1 import BiMamba1Config, BiMamba1Model
from scaling_study.models.esm2 import ESM2Config, ESM2Model


def count_total_params(model: nn.Module) -> int:
    """Count unique trainable parameters (respecting weight tying; safe on meta device)."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def count_non_embedding_params(model: nn.Module) -> int:
    """Count unique trainable non-embedding parameters (excludes token_emb.weight; safe on meta device)."""
    emb_id = id(model.token_emb.weight) if hasattr(model, "token_emb") else -1
    seen: set[int] = {emb_id}
    total = 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def count_linear_weight_params(model: nn.Module) -> int:
    """Total number of scalar weights across all nn.Linear layers (including tied decoder weight)."""
    return sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))


def estimate_esm2_flops(
    cfg: ESM2Config,
    seq_lengths: Sequence[int],
    include_backward: bool = True,
) -> int:
    """Exact analytic FLOPs for ESM-2 over a batch of packed sequence lengths."""
    total_tokens = sum(int(L) for L in seq_lengths)
    sum_l2 = sum(int(L) * int(L) for L in seq_lengths)
    d = cfg.d_model
    d_ff = cfg.d_ff

    # Per-layer linear weights: QKV (3d^2) + Out (d^2) + FFN (2*d*d_ff for GELU or 3*d*d_ff for SwiGLU)
    ffn_mult = 2 if cfg.ffn_type == "gelu" else 3
    per_layer_linear = (4 * d * d) + (ffn_mult * d * d_ff)
    head_linear = (d * d) + (d * cfg.vocab_size)
    total_linear = cfg.n_layers * per_layer_linear + head_linear

    # Forward FLOPs: 2 * linear_weights * T  +  4 * n_layers * d * sum(L_i^2) for QK^T + AV
    fwd_linear = 2 * total_linear * total_tokens
    fwd_attn = 4 * cfg.n_layers * d * sum_l2
    fwd_total = fwd_linear + fwd_attn
    return 3 * fwd_total if include_backward else fwd_total


def estimate_bimamba1_flops(
    cfg: BiMamba1Config,
    seq_lengths: Sequence[int],
    include_backward: bool = True,
) -> int:
    """Exact analytic FLOPs for Bidirectional Mamba-1 over a batch of packed sequence lengths."""
    total_tokens = sum(int(L) for L in seq_lengths)
    d = cfg.d_model
    d_in = cfg.d_inner
    d_st = cfg.d_state
    d_conv = cfg.d_conv
    dt_rank = cfg.resolved_dt_rank

    # Per-branch SSM linear weights: x_proj (d_in * (dt_rank + 2*d_st)) + dt_proj (dt_rank * d_in)
    per_branch_ssm_linear = d_in * (dt_rank + 2 * d_st) + (dt_rank * d_in)
    if cfg.block_type == "shared":
        io_linear = (2 * d * d_in) + (d_in * d)
    else:
        io_linear = 2 * ((2 * d * d_in) + (d_in * d))

    per_layer_linear = io_linear + 2 * per_branch_ssm_linear
    if cfg.block_type == "hybrid":
        ffn_mult = 2 if cfg.ffn_type == "gelu" else 3
        per_layer_linear += ffn_mult * d * cfg.d_ff

    head_linear = (d * d) + (d * cfg.vocab_size)
    total_linear = cfg.n_layers * per_layer_linear + head_linear

    # Depthwise conv1d (both fwd & rev directions): 2 * (2 * d_in * d_conv) per layer per token
    fwd_conv = cfg.n_layers * 2 * (2 * d_in * d_conv) * total_tokens
    # Selective scan (both fwd & rev directions):
    # Per direction per token: dA (d_in*d_st), dB_u (2*d_in*d_st), state update (2*d_in*d_st),
    # readout C*h (2*d_in*d_st) -> ~7-9 * d_in * d_st FLOPs. Using 9 * d_in * d_st (standard Gu & Dao convention).
    fwd_scan = cfg.n_layers * 2 * (9 * d_in * d_st) * total_tokens
    fwd_linear = 2 * total_linear * total_tokens

    fwd_total = fwd_linear + fwd_conv + fwd_scan
    return 3 * fwd_total if include_backward else fwd_total


def estimate_step_flops(
    cfg: ESM2Config | BiMamba1Config,
    seq_lengths: Sequence[int],
    include_backward: bool = True,
) -> int:
    if isinstance(cfg, ESM2Config):
        return estimate_esm2_flops(cfg, seq_lengths, include_backward=include_backward)
    if isinstance(cfg, BiMamba1Config):
        return estimate_bimamba1_flops(cfg, seq_lengths, include_backward=include_backward)
    raise TypeError(f"Unsupported config type: {type(cfg)}")


def measure_torch_forward_flops(model: nn.Module, batch: PackedBatch) -> int:
    """Measure forward matmul/conv/attention FLOPs via PyTorch FlopCounterMode."""
    with FlopCounterMode(display=False) as fc:
        _ = model.forward_packed(batch)
    return int(fc.get_total_flops())


def load_scale_configs(
    models_yaml: Path,
    scale_tag: str,
    overrides: dict | None = None,
) -> tuple[ESM2Config, BiMamba1Config]:
    """Load matched (ESM2Config, BiMamba1Config) pair for a given scale tag from configs/models.yaml."""
    raw = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    vocab_size = int(raw.get("vocab_size", 33))
    scale = raw["scales"][scale_tag]
    d_model = int(scale["d_model"])

    esm_kw = dict(raw["defaults"]["esm2"])
    esm_kw.update(scale["esm2"])
    esm_kw["vocab_size"] = vocab_size
    esm_kw["d_model"] = d_model

    mamba_kw = dict(raw["defaults"]["bimamba1"])
    mamba_kw.update(scale["bimamba1"])
    mamba_kw["vocab_size"] = vocab_size
    mamba_kw["d_model"] = d_model

    if overrides:
        for k, v in overrides.get("esm2", {}).items():
            esm_kw[k] = v
        for k, v in overrides.get("bimamba1", {}).items():
            mamba_kw[k] = v

    return ESM2Config(**esm_kw), BiMamba1Config(**mamba_kw)
