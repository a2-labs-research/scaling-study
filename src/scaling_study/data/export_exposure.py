"""Reconstruct the exact training sequences seen by a run from its exposure.json and immutable partitions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scaling_study.data.tokenizer import decode_tokens


def compute_exposure_sha256(
    corpus_dir: Path,
    partitions_full: list[str],
    partition_partial: dict | None,
) -> str:
    """Compute a deterministic rollup SHA-256 over the exact sequence SHA-256 hashes seen in order."""
    h = hashlib.sha256()
    for pid in partitions_full:
        tbl = pq.read_table(corpus_dir / pid / "index.parquet", columns=["seq_sha256"])
        for seq_h in tbl.column("seq_sha256").to_pylist():
            h.update(seq_h.encode("ascii"))
    if partition_partial is not None:
        pid = partition_partial["partition_id"]
        start = int(partition_partial.get("start_idx", 0))
        end = int(partition_partial["end_idx_exclusive"])
        tbl = pq.read_table(corpus_dir / pid / "index.parquet", columns=["seq_sha256"])
        for seq_h in tbl.column("seq_sha256").to_pylist()[start:end]:
            h.update(seq_h.encode("ascii"))
    return h.hexdigest()


def export_seen_sequences(
    exposure_json_path: Path,
    corpus_dir: Path,
    out_fasta: Path,
    verify_hash: bool = True,
) -> dict[str, str]:
    """Decode and write a FASTA of every sequence seen by the run recorded in exposure.json."""
    exp = json.loads(exposure_json_path.read_text(encoding="utf-8"))
    partitions_full: list[str] = list(exp.get("partitions_full", []))
    partition_partial: dict | None = exp.get("partition_partial")

    if verify_hash and "exposure_sha256" in exp:
        actual = compute_exposure_sha256(corpus_dir, partitions_full, partition_partial)
        if actual != exp["exposure_sha256"]:
            raise ValueError(f"Exposure SHA-256 mismatch: expected {exp['exposure_sha256']}, got {actual}")

    slices: list[tuple[str, int, int | None]] = [(pid, 0, None) for pid in partitions_full]
    if partition_partial is not None:
        slices.append(
            (
                partition_partial["partition_id"],
                int(partition_partial.get("start_idx", 0)),
                int(partition_partial["end_idx_exclusive"]),
            )
        )

    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    with out_fasta.open("w", encoding="ascii") as fh:
        for pid, start, end in slices:
            pdir = corpus_dir / pid
            tokens = np.memmap(pdir / "tokens.bin", dtype=np.uint8, mode="r")
            offsets = np.fromfile(pdir / "offsets.bin", dtype=np.uint64)
            n_seqs = len(offsets) - 1
            stop = n_seqs if end is None else min(end, n_seqs)
            for idx in range(start, stop):
                seq = decode_tokens(tokens[int(offsets[idx]) : int(offsets[idx + 1])])
                key = f"{pid}:{idx}"
                seen[key] = seq
                fh.write(f">{key}\n{seq}\n")
    return seen
