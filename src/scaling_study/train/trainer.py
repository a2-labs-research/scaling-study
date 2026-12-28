"""Hardware-agnostic fixed-FLOP training loop with JSONL telemetry and exposure.json logging."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from scaling_study.data.dataloader import PackedBatch, PartitionPackedStream
from scaling_study.eval.mlm_eval import evaluate_mlm_batches
from scaling_study.models.flops import count_non_embedding_params, count_total_params, estimate_step_flops
from scaling_study.train.optim import build_adamw, compute_flop_cosine_lr


@dataclass
class TrainConfig:
    target_flops: float
    global_batch_tokens: int = 65536
    lr: float = 1e-3
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.10
    precision: str = "bf16"  # "bf16" | "fp32"
    device: str = "cuda"
    log_interval_steps: int = 50
    val_interval_frac: float = 0.10
    seed: int = 0


def _save_weights_only(model: nn.Module, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model_state_dict": state, "meta": meta}, path)


def run_fixed_flop_training(
    model: nn.Module,
    cfg: TrainConfig,
    train_stream: PartitionPackedStream,
    run_dir: Path,
    val_batches: Iterable[PackedBatch] | None = None,
) -> dict:
    """Train model until exact flops_cumulative >= cfg.target_flops, saving telemetry and exposure.json."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = model.to(device)
    model.train()

    use_bf16 = cfg.precision == "bf16" and device.type in ("cuda", "mps")
    optimizer = build_adamw(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        beta1=cfg.beta1,
        beta2=cfg.beta2,
        eps=cfg.eps,
    )

    n_total = count_total_params(model)
    n_non_emb = count_non_embedding_params(model)
    telemetry_path = run_dir / "telemetry.jsonl"
    header = {
        "event": "run_start",
        "arch": type(model).__name__,
        "n_total_params": n_total,
        "n_non_emb_params": n_non_emb,
        "train_config": asdict(cfg),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else ("Apple Silicon MPS" if device.type == "mps" else "cpu"),
    }
    telemetry_fh = telemetry_path.open("w", encoding="utf-8")
    telemetry_fh.write(json.dumps(header) + "\n")
    telemetry_fh.flush()

    step = 0
    flops_cumulative = 0
    tokens_seen = 0
    masked_tokens_seen = 0
    best_val_loss = float("inf")
    next_val_flop = cfg.target_flops * cfg.val_interval_frac
    t0 = time.perf_counter()

    stream_iter = iter(train_stream)
    val_list = list(val_batches) if val_batches is not None else None

    try:
        while flops_cumulative < cfg.target_flops:
            lr_now = compute_flop_cosine_lr(
                flops_cumulative, cfg.target_flops, cfg.lr, cfg.warmup_frac, cfg.min_lr_ratio
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)

            # Collect microbatches until global_batch_tokens reached (or budget hit).
            step_batches: list[PackedBatch] = []
            step_valid_tokens = 0
            step_total_slots = 0
            step_masked_tokens = 0
            step_flops = 0

            while step_valid_tokens < cfg.global_batch_tokens:
                try:
                    mb = next(stream_iter)
                except StopIteration as exc:
                    raise RuntimeError(
                        f"Training partition stream exhausted at {tokens_seen} tokens before reaching target_flops={cfg.target_flops:.3e}"
                    ) from exc
                step_batches.append(mb)
                step_valid_tokens += mb.valid_len
                step_total_slots += int(mb.input_ids.shape[1])
                step_masked_tokens += mb.num_masked
                step_flops += estimate_step_flops(model.cfg, mb.seq_lengths, include_backward=True)  # type: ignore[arg-type]
                if flops_cumulative + step_flops >= cfg.target_flops:
                    break

            # Exact token-weighted cross-entropy across all microbatches in this global step.
            step_loss_sum = 0.0
            denom = max(step_masked_tokens, 1)
            for mb in step_batches:
                mb_dev = mb.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model.forward_packed(mb_dev)  # type: ignore[operator]
                    loss_sum = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        mb_dev.labels.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    scaled = loss_sum / denom
                scaled.backward()
                step_loss_sum += float(loss_sum.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
            optimizer.step()

            step += 1
            flops_cumulative += step_flops
            tokens_seen += step_valid_tokens
            masked_tokens_seen += step_masked_tokens
            step_loss = step_loss_sum / denom
            pad_frac = 1.0 - (step_valid_tokens / max(step_total_slots, 1))

            if step == 1 or step % cfg.log_interval_steps == 0 or flops_cumulative >= cfg.target_flops:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                if device.type == "cuda":
                    peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                elif device.type == "mps":
                    peak_mem_mb = float(torch.mps.current_allocated_memory() / (1024 * 1024))
                else:
                    peak_mem_mb = 0.0
                row = {
                    "event": "train_step",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "masked_tokens_seen": masked_tokens_seen,
                    "flops_cumulative": flops_cumulative,
                    "wall_clock_sec": round(elapsed, 3),
                    "train_loss": round(step_loss, 6),
                    "grad_norm": round(grad_norm, 6),
                    "lr": lr_now,
                    "peak_mem_mb": round(peak_mem_mb, 1),
                    "tokens_per_sec": round(tokens_seen / elapsed, 1),
                    "padding_fraction": round(pad_frac, 6),
                    "current_partition_id": train_stream.current_partition_id,
                    "partition_seq_cursor": train_stream.current_seq_cursor,
                }
                telemetry_fh.write(json.dumps(row) + "\n")
                telemetry_fh.flush()

            if val_list is not None and (flops_cumulative >= next_val_flop or flops_cumulative >= cfg.target_flops):
                val_metrics = evaluate_mlm_batches(model, val_list, device=device, use_bf16=use_bf16)
                model.train()
                val_row = {
                    "event": "val_eval",
                    "step": step,
                    "flops_cumulative": flops_cumulative,
                    "tokens_seen": tokens_seen,
                    **val_metrics,
                }
                telemetry_fh.write(json.dumps(val_row) + "\n")
                telemetry_fh.flush()
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    _save_weights_only(model, run_dir / "best.pt", {"step": step, "flops": flops_cumulative, **val_metrics})
                while next_val_flop <= flops_cumulative:
                    next_val_flop += cfg.target_flops * cfg.val_interval_frac

        exposure = train_stream.exposure_record()
        (run_dir / "exposure.json").write_text(json.dumps(exposure, indent=2) + "\n", encoding="utf-8")

        final_summary = {
            "event": "run_end",
            "step": step,
            "tokens_seen": tokens_seen,
            "masked_tokens_seen": masked_tokens_seen,
            "flops_cumulative": flops_cumulative,
            "wall_clock_sec": round(time.perf_counter() - t0, 3),
            "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
            "exposure_sha256": exposure["exposure_sha256"],
        }
        telemetry_fh.write(json.dumps(final_summary) + "\n")
        _save_weights_only(model, run_dir / "final.pt", final_summary)
        return final_summary
    finally:
        telemetry_fh.close()
