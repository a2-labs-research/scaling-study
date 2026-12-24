"""Stream UniRef50 / OMG_prot50 into immutable, content-addressed uint8 memmap partitions + sequence ledgers."""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scaling_study.data.decontaminate import DecontamConfig, read_fasta, run_firewall
from scaling_study.data.tokenizer import encode_sequence, normalize_sequence, sha256_mtrim, sha256_seq, unknown_fraction


@dataclass(frozen=True)
class SeqRecord:
    source_id: str
    sequence: str
    source_shard: str


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def iter_fasta_gz(path: Path) -> Iterator[SeqRecord]:
    shard_name = path.name
    cur_id: str | None = None
    chunks: list[str] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    yield SeqRecord(cur_id, "".join(chunks), shard_name)
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if cur_id is not None:
            yield SeqRecord(cur_id, "".join(chunks), shard_name)


def iter_parquet_glob(pattern: str, id_col: str = "id", seq_col: str = "sequence") -> Iterator[SeqRecord]:
    for fp_str in sorted(glob.glob(pattern)):
        fp = Path(fp_str)
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=65536, columns=[id_col, seq_col]):
            ids = batch.column(0).to_pylist()
            seqs = batch.column(1).to_pylist()
            for sid, seq in zip(ids, seqs):
                if seq:
                    yield SeqRecord(str(sid), str(seq), fp.name)


def write_immutable_partitions(
    records: list[SeqRecord],
    out_dir: Path,
    corpus_name: str,
    tokens_per_partition: int = 100_000_000,
    shuffle_seed: int = 1337,
    val_blocklist_sha256: str = "",
) -> dict:
    """Shuffle clean records deterministically and write immutable numbered partitions part_000..part_K."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(shuffle_seed)
    order = rng.permutation(len(records))

    partitions_meta: list[dict] = []
    part_idx = 0
    cursor = 0
    n_total = len(records)

    while cursor < n_total:
        part_id = f"part_{part_idx:03d}"
        part_dir = out_dir / part_id
        part_dir.mkdir(parents=True, exist_ok=True)

        token_chunks: list[np.ndarray] = []
        offsets: list[int] = [0]
        local_ids: list[int] = []
        source_ids: list[str] = []
        hashes: list[str] = []
        mtrim_hashes: list[str] = []
        lengths_aa: list[int] = []
        source_shards: list[str] = []

        tok_count = 0
        local_idx = 0
        while cursor < n_total and (tok_count < tokens_per_partition or local_idx == 0):
            rec = records[int(order[cursor])]
            enc = encode_sequence(rec.sequence, add_special_tokens=True)
            token_chunks.append(enc)
            tok_count += len(enc)
            offsets.append(tok_count)
            local_ids.append(local_idx)
            source_ids.append(rec.source_id)
            hashes.append(sha256_seq(rec.sequence))
            mtrim_hashes.append(sha256_mtrim(rec.sequence))
            lengths_aa.append(len(rec.sequence))
            source_shards.append(rec.source_shard)
            local_idx += 1
            cursor += 1

        tokens_arr = np.concatenate(token_chunks) if token_chunks else np.empty(0, dtype=np.uint8)
        offsets_arr = np.asarray(offsets, dtype=np.uint64)

        tokens_path = part_dir / "tokens.bin"
        offsets_path = part_dir / "offsets.bin"
        index_path = part_dir / "index.parquet"
        manifest_path = part_dir / "manifest.json"

        tokens_arr.tofile(tokens_path)
        offsets_arr.tofile(offsets_path)

        table = pa.table(
            {
                "partition_id": pa.array([part_id] * local_idx, type=pa.string()),
                "local_idx": pa.array(local_ids, type=pa.int64()),
                "source_id": pa.array(source_ids, type=pa.string()),
                "seq_sha256": pa.array(hashes, type=pa.string()),
                "seq_sha256_mtrim": pa.array(mtrim_hashes, type=pa.string()),
                "length_aa": pa.array(lengths_aa, type=pa.int32()),
                "source_shard": pa.array(source_shards, type=pa.string()),
            }
        )
        pq.write_table(table, index_path, compression="zstd")

        part_manifest = {
            "corpus": corpus_name,
            "partition_id": part_id,
            "num_sequences": local_idx,
            "num_tokens": int(tok_count),
            "tokens_sha256": sha256_file(tokens_path),
            "offsets_sha256": sha256_file(offsets_path),
            "index_sha256": sha256_file(index_path),
            "mlm_val_blocklist_sha256": val_blocklist_sha256,
        }
        manifest_path.write_text(json.dumps(part_manifest, indent=2) + "\n", encoding="utf-8")
        partitions_meta.append(part_manifest)
        part_idx += 1

    corpus_manifest = {
        "corpus": corpus_name,
        "shuffle_seed": shuffle_seed,
        "tokens_per_partition": tokens_per_partition,
        "mlm_val_blocklist_sha256": val_blocklist_sha256,
        "total_sequences": sum(p["num_sequences"] for p in partitions_meta),
        "total_tokens": sum(p["num_tokens"] for p in partitions_meta),
        "partitions": partitions_meta,
    }
    corpus_manifest_path = out_dir / "corpus_manifest.json"
    corpus_manifest_path.write_text(json.dumps(corpus_manifest, indent=2) + "\n", encoding="utf-8")
    corpus_manifest["corpus_manifest_sha256"] = sha256_file(corpus_manifest_path)
    return corpus_manifest


def filter_and_decontaminate_records(
    raw_records: Iterator[SeqRecord],
    val_blocklist_path: Path | None = None,
    min_len_aa: int = 32,
    max_len_aa: int = 1022,
    max_unknown_frac: float = 0.05,
    decontam_cfg: DecontamConfig | None = None,
) -> tuple[list[SeqRecord], dict]:
    """Normalize, length-filter, exact-dedup, and run 4-layer decontamination against val blocklist."""
    seen_hashes: set[str] = set()
    cleaned: list[SeqRecord] = []
    n_raw = 0
    n_len_or_unk_drop = 0
    n_dup_drop = 0

    for rec in raw_records:
        n_raw += 1
        seq = normalize_sequence(rec.sequence)
        if not (min_len_aa <= len(seq) <= max_len_aa) or unknown_fraction(seq) > max_unknown_frac:
            n_len_or_unk_drop += 1
            continue
        h = sha256_seq(seq)
        if h in seen_hashes:
            n_dup_drop += 1
            continue
        seen_hashes.add(h)
        cleaned.append(SeqRecord(rec.source_id, seq, rec.source_shard))

    firewall_summary: dict[str, int] = {}
    if val_blocklist_path is not None and val_blocklist_path.exists():
        blocklist = read_fasta(val_blocklist_path)
        cand_map = {f"c_{i}": r.sequence for i, r in enumerate(cleaned)}
        fw = run_firewall(cand_map, blocklist, cfg=decontam_cfg, bidirectional_mmseqs=True)
        firewall_summary = fw.summary()
        cleaned = [r for i, r in enumerate(cleaned) if f"c_{i}" not in fw.flagged_ids]

    stats = {
        "n_raw": n_raw,
        "n_len_or_unk_drop": n_len_or_unk_drop,
        "n_dup_drop": n_dup_drop,
        "firewall": firewall_summary,
        "n_kept": len(cleaned),
    }
    return cleaned, stats
