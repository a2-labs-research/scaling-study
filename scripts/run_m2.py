#!/usr/bin/env python3
"""Run M2 (C0 smoke + C1 per-architecture LR calibration) on Apple M5 Ultra MPS."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from scaling_study.data.dataloader import PackedBatch, PartitionPackedStream
from scaling_study.models.bimamba1 import BiMamba1Model
from scaling_study.models.esm2 import ESM2Model
from scaling_study.models.flops import load_scale_configs
from scaling_study.train.trainer import TrainConfig, run_fixed_flop_training

REPO_ROOT = Path("/Users/keyanazbijari-studio/Projects/scaling-study")
PARTITIONS_ROOT = REPO_ROOT / "partitions"
RUNS_ROOT = REPO_ROOT / "runs"


def build_fixed_val_batches(val_dir: Path, max_seqs: int = 2000, pack_max_tokens: int = 2048) -> list[PackedBatch]:
    """Build deterministic fixed validation batches (first max_seqs sequences)."""
    stream = PartitionPackedStream(
        corpus_dir=val_dir,
        pack_max_tokens=pack_max_tokens,
        mask_seed=42,
    )
    batches: list[PackedBatch] = []
    seen = 0
    for batch in stream:
        batches.append(batch)
        seen += len(batch.seq_lengths)
        if seen >= max_seqs:
            break
    return batches


def format_lr(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def run_single(
    group: str,
    arch: str,
    scale: str,
    target_flops: float,
    lr: float,
    global_batch_tokens: int,
    pack_max_tokens: int,
    train_corpus_dir: Path,
    val_batches: list[PackedBatch],
    seed: int = 0,
) -> dict:
    run_name = f"{arch}_{scale}_lr{format_lr(lr)}"
    run_dir = RUNS_ROOT / group / run_name
    exp_path = run_dir / "exposure.json"
    if exp_path.exists():
        print(f"[M2] Skipping already completed run: {group}/{run_name}", flush=True)
        # Load final run_end summary from telemetry
        lines = (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
        for line in reversed(lines):
            rec = json.loads(line)
            if rec.get("event") == "run_end":
                return {"run_id": f"{group}/{run_name}", "arch": arch, "scale": scale, "lr": lr, "target_flops": target_flops, **rec}
        return {"run_id": f"{group}/{run_name}", "arch": arch, "scale": scale, "lr": lr, "target_flops": target_flops}

    print(f"\n[M2] Starting {group}/{run_name} (target_flops={target_flops:.1e}, lr={lr}, batch={global_batch_tokens})", flush=True)
    e_cfg, m_cfg = load_scale_configs(REPO_ROOT / "configs" / "models.yaml", scale)
    model = ESM2Model(e_cfg) if arch == "esm2" else BiMamba1Model(m_cfg)

    train_stream = PartitionPackedStream(
        corpus_dir=train_corpus_dir,
        pack_max_tokens=pack_max_tokens,
        mask_seed=seed,
    )
    tcfg = TrainConfig(
        target_flops=target_flops,
        global_batch_tokens=global_batch_tokens,
        lr=lr,
        precision="bf16",
        device="mps",
        log_interval_steps=10,
        val_interval_frac=0.20,
        seed=seed,
    )
    summary = run_fixed_flop_training(
        model=model,
        cfg=tcfg,
        train_stream=train_stream,
        run_dir=run_dir,
        val_batches=val_batches,
    )
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    res = {
        "run_id": f"{group}/{run_name}",
        "group": group,
        "arch": arch,
        "scale": scale,
        "lr": lr,
        "target_flops": target_flops,
        **summary,
    }
    print(
        f"[M2] Finished {group}/{run_name}: steps={summary['step']}, "
        f"best_val_loss={summary['best_val_loss']}, wall={summary['wall_clock_sec']}s",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    budgets = yaml.safe_load((REPO_ROOT / "configs" / "budgets.yaml").read_text(encoding="utf-8"))

    train_dir = PARTITIONS_ROOT / "uniref50_1B"
    val_dir = PARTITIONS_ROOT / "splits" / "val_uniref50"
    print(f"[M2] Loading fixed val_uniref50 subset (2000 seqs) from {val_dir}...", flush=True)
    val_batches = build_fixed_val_batches(val_dir, max_seqs=2000, pack_max_tokens=2048)
    print(f"[M2] Prepared {len(val_batches)} packed val batches", flush=True)

    results: list[dict] = []
    summary_path = RUNS_ROOT / "m2_summary.json"

    def save_progress() -> None:
        summary_path.write_text(
            json.dumps({"updated_at": time.time(), "elapsed_sec": round(time.time() - t0, 1), "runs": results}, indent=2) + "\n",
            encoding="utf-8",
        )

    # Stage 1: C0 Smoke & Throughput Profile (S1, S2, S3 x ESM-2 & BiMamba-1)
    # Use pack_max_tokens=8192 for ESM-2 (111k-173k tok/s, <250MB) and 2048 for BiMamba-1 (keeps parallel-scan memory small & safe on MPS).
    c0 = budgets["budgets"]["C0"]
    for scale in c0["scales"]:
        for arch in ["esm2", "bimamba1"]:
            pack_tok = 8192 if arch == "esm2" else 4096
            res = run_single(
                group="m2_c0",
                arch=arch,
                scale=scale,
                target_flops=float(c0["flops"]),
                lr=float(budgets["training"]["default_lr"]),
                global_batch_tokens=int(c0["global_batch_tokens"]),
                pack_max_tokens=pack_tok,
                train_corpus_dir=train_dir,
                val_batches=val_batches,
            )
            results.append(res)
            save_progress()

    # Stage 2: C1 Per-Architecture LR Calibration (S2, S4 x 5 LRs x ESM-2 & BiMamba-1)
    cal = budgets["lr_calibration"]
    c1 = budgets["budgets"][cal["budget_tier"]]
    for scale in cal["scales"]:
        for arch in ["esm2", "bimamba1"]:
            pack_tok = 8192 if arch == "esm2" else 4096
            for lr in cal["lrs"]:
                res = run_single(
                    group="m2_c1",
                    arch=arch,
                    scale=scale,
                    target_flops=float(c1["flops"]),
                    lr=float(lr),
                    global_batch_tokens=int(c1["global_batch_tokens"]),
                    pack_max_tokens=pack_tok,
                    train_corpus_dir=train_dir,
                    val_batches=val_batches,
                )
                results.append(res)
                save_progress()

    print(f"\n[M2] All M2 calibration runs complete in {time.time() - t0:.1f}s! Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
