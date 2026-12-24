"""Deterministic partition-tracked, sequence-packed MLM dataloader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from scaling_study.data.build_partitions import sha256_file
from scaling_study.data.export_exposure import compute_exposure_sha256
from scaling_study.data.tokenizer import CANONICAL_AA_IDS, CLS_ID, EOS_ID, MASK_ID, PAD_ID


@dataclass
class PackedBatch:
    input_ids: torch.Tensor       # (1, T_pack) int64
    labels: torch.Tensor          # (1, T_pack) int64 (-100 where unmasked)
    cu_seqlens: torch.Tensor      # (K + 1,) int32
    seq_idx: torch.Tensor         # (1, T_pack) int32 (-1 on trailing fill)
    pos_ids: torch.Tensor         # (1, T_pack) int64 (resets 0..L_i-1 per seq)
    rev_idx: torch.Tensor         # (T_pack,) int64 (within-seq segment-reversal involution)
    valid_len: int                # sum of real sequence lengths
    seq_lengths: list[int]        # exact unpadded lengths for exact FLOPs
    num_masked: int               # number of masked tokens contributing to loss

    def to(self, device: torch.device | str) -> "PackedBatch":
        return PackedBatch(
            input_ids=self.input_ids.to(device, non_blocking=True),
            labels=self.labels.to(device, non_blocking=True),
            cu_seqlens=self.cu_seqlens.to(device, non_blocking=True),
            seq_idx=self.seq_idx.to(device, non_blocking=True),
            pos_ids=self.pos_ids.to(device, non_blocking=True),
            rev_idx=self.rev_idx.to(device, non_blocking=True),
            valid_len=self.valid_len,
            seq_lengths=self.seq_lengths,
            num_masked=self.num_masked,
        )


def build_packed_batch(
    sequences: list[np.ndarray],
    rng: np.random.Generator,
    pack_max_tokens: int | None = None,
    mask_prob: float = 0.15,
    mask_token_prob: float = 0.80,
    random_token_prob: float = 0.10,
) -> PackedBatch:
    """Pack a list of uint8 token arrays into a single contiguous MLM PackedBatch."""
    if not sequences:
        raise ValueError("Cannot build PackedBatch from empty sequence list")

    seq_lengths = [int(len(s)) for s in sequences]
    valid_len = sum(seq_lengths)
    total_len = valid_len if pack_max_tokens is None else max(valid_len, pack_max_tokens)

    input_ids = np.full(total_len, PAD_ID, dtype=np.int64)
    labels = np.full(total_len, -100, dtype=np.int64)
    seq_idx = np.full(total_len, -1, dtype=np.int32)
    pos_ids = np.zeros(total_len, dtype=np.int64)
    rev_idx = np.arange(total_len, dtype=np.int64)
    cu_seqlens = np.zeros(len(sequences) + 1, dtype=np.int32)

    offset = 0
    num_masked = 0
    for i, seq in enumerate(sequences):
        L = len(seq)
        end = offset + L
        cu_seqlens[i + 1] = end
        seq_idx[offset:end] = i
        pos_ids[offset:end] = np.arange(L, dtype=np.int64)
        # In-place segment reversal involution for BiMamba reverse branch.
        rev_idx[offset:end] = np.arange(end - 1, offset - 1, -1, dtype=np.int64)

        toks = seq.astype(np.int64, copy=True)
        maskable = (toks != CLS_ID) & (toks != EOS_ID) & (toks != PAD_ID)
        draw = rng.random(L)
        chosen = maskable & (draw < mask_prob)
        if maskable.any() and not chosen.any():
            valid_positions = np.flatnonzero(maskable)
            chosen[int(rng.choice(valid_positions))] = True

        chosen_idx = np.flatnonzero(chosen)
        labels[offset + chosen_idx] = toks[chosen_idx]
        num_masked += len(chosen_idx)

        sub_draw = rng.random(len(chosen_idx))
        for j, pos in enumerate(chosen_idx):
            u = sub_draw[j]
            if u < mask_token_prob:
                toks[pos] = MASK_ID
            elif u < mask_token_prob + random_token_prob:
                toks[pos] = int(CANONICAL_AA_IDS[rng.integers(0, len(CANONICAL_AA_IDS))])

        input_ids[offset:end] = toks
        offset = end

    return PackedBatch(
        input_ids=torch.from_numpy(input_ids).unsqueeze(0),
        labels=torch.from_numpy(labels).unsqueeze(0),
        cu_seqlens=torch.from_numpy(cu_seqlens),
        seq_idx=torch.from_numpy(seq_idx).unsqueeze(0),
        pos_ids=torch.from_numpy(pos_ids).unsqueeze(0),
        rev_idx=torch.from_numpy(rev_idx),
        valid_len=valid_len,
        seq_lengths=seq_lengths,
        num_masked=num_masked,
    )


class PartitionPackedStream:
    """Deterministic single-epoch stream over immutable partitions emitting PackedBatches and tracking exact exposure."""

    def __init__(
        self,
        corpus_dir: Path,
        pack_max_tokens: int = 2048,
        mask_seed: int = 0,
        mask_prob: float = 0.15,
        pad_to_max: bool = False,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.manifest_path = self.corpus_dir / "corpus_manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.corpus_manifest_sha256 = sha256_file(self.manifest_path)
        self.pack_max_tokens = pack_max_tokens
        self.mask_prob = mask_prob
        self.pad_to_max = pad_to_max
        self.rng = np.random.default_rng(mask_seed)

        self.partitions: list[str] = [p["partition_id"] for p in self.manifest["partitions"]]
        self.partitions_full: list[str] = []
        self.current_partition_id: str | None = None
        self.current_seq_cursor: int = 0
        self.total_sequences_seen: int = 0
        self.total_tokens_seen: int = 0

    def _iter_raw_sequences(self) -> Iterator[tuple[str, int, np.ndarray]]:
        for pid in self.partitions:
            pdir = self.corpus_dir / pid
            tokens = np.memmap(pdir / "tokens.bin", dtype=np.uint8, mode="r")
            offsets = np.fromfile(pdir / "offsets.bin", dtype=np.uint64)
            n_seqs = len(offsets) - 1
            for idx in range(n_seqs):
                yield pid, idx, np.array(tokens[int(offsets[idx]) : int(offsets[idx + 1])], dtype=np.uint8)

    def __iter__(self) -> Iterator[PackedBatch]:
        buf: list[np.ndarray] = []
        buf_meta: list[tuple[str, int]] = []
        buf_len = 0

        for pid, idx, seq in self._iter_raw_sequences():
            L = len(seq)
            if L > self.pack_max_tokens:
                raise ValueError(f"Sequence length {L} exceeds pack_max_tokens={self.pack_max_tokens}")
            if buf and buf_len + L > self.pack_max_tokens:
                self._commit_exposure(buf_meta, buf_len)
                yield build_packed_batch(
                    buf,
                    self.rng,
                    pack_max_tokens=self.pack_max_tokens if self.pad_to_max else None,
                    mask_prob=self.mask_prob,
                )
                buf, buf_meta, buf_len = [], [], 0
            buf.append(seq)
            buf_meta.append((pid, idx))
            buf_len += L

        if buf:
            self._commit_exposure(buf_meta, buf_len)
            yield build_packed_batch(
                buf,
                self.rng,
                pack_max_tokens=self.pack_max_tokens if self.pad_to_max else None,
                mask_prob=self.mask_prob,
            )

    def _commit_exposure(self, buf_meta: list[tuple[str, int]], buf_tokens: int) -> None:
        for pid, idx in buf_meta:
            if self.current_partition_id is not None and pid != self.current_partition_id:
                if self.current_partition_id not in self.partitions_full:
                    self.partitions_full.append(self.current_partition_id)
            self.current_partition_id = pid
            self.current_seq_cursor = idx + 1
            self.total_sequences_seen += 1
        self.total_tokens_seen += buf_tokens

    def exposure_record(self) -> dict:
        """Build exact exposure.json dictionary for checkpointing and future downstream eval filtering."""
        part_sizes = {p["partition_id"]: int(p["num_sequences"]) for p in self.manifest["partitions"]}
        full = list(self.partitions_full)
        partial: dict | None = None
        if self.current_partition_id is not None:
            if self.current_seq_cursor >= part_sizes[self.current_partition_id]:
                if self.current_partition_id not in full:
                    full.append(self.current_partition_id)
            else:
                partial = {
                    "partition_id": self.current_partition_id,
                    "start_idx": 0,
                    "end_idx_exclusive": self.current_seq_cursor,
                }
        exp_sha = compute_exposure_sha256(self.corpus_dir, full, partial)
        return {
            "corpus": self.manifest["corpus"],
            "corpus_manifest_sha256": self.corpus_manifest_sha256,
            "partitions_full": full,
            "partition_partial": partial,
            "total_sequences_seen": self.total_sequences_seen,
            "total_tokens_seen": self.total_tokens_seen,
            "exposure_sha256": exp_sha,
        }
