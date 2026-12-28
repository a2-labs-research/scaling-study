#!/usr/bin/env python3
"""Build decontaminated 1M, 100M, and 1B token sequence set partitions for UniRef50 and OMG_prot50."""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scaling_study.data.build_partitions import SeqRecord, sha256_file, write_immutable_partitions
from scaling_study.data.decontaminate import (
    DecontamConfig,
    _l1_exact_and_mtrim,
    _run_mmseqs_pass,
    read_fasta,
    write_fasta,
)
from scaling_study.data.tokenizer import normalize_sequence, sha256_seq, unknown_fraction

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/Users/keyanazbijari-studio/data"))
OUT_ROOT = Path("/Users/keyanazbijari-studio/Projects/scaling-study/partitions")

BUCKETS = [(32, 128), (128, 256), (256, 512), (512, 1023)]
VAL_PER_BUCKET = 2500
EXTRAP_COUNT = 2000
TARGET_SIZES = [
    ("1M", 1_000_000, 1_000_000),
    ("100M", 100_000_000, 100_000_000),
    ("1B", 1_000_000_000, 100_000_000),
]


def bucket_idx(length: int) -> int:
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= length < hi:
            return i
    return -1


def sample_uniref50(
    fasta_gz: Path,
    train_reservoir_size: int = 5_500_000,
    seed: int = 42,
) -> tuple[list[SeqRecord], list[SeqRecord], list[SeqRecord]]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    val_buckets: list[list[SeqRecord]] = [[] for _ in BUCKETS]
    val_seen = [0] * len(BUCKETS)
    extrap_res: list[SeqRecord] = []
    extrap_seen = 0
    train_res: list[SeqRecord] = []
    train_seen = 0

    proc = subprocess.Popen(
        ["gzcat", str(fasta_gz)],
        stdout=subprocess.PIPE,
        text=True,
        encoding="ascii",
        errors="ignore",
        bufsize=1 << 20,
    )
    assert proc.stdout is not None

    cur_id: str | None = None
    chunks: list[str] = []
    shard_name = fasta_gz.name
    n_raw = 0

    def handle_record(sid: str, raw_seq: str) -> None:
        nonlocal extrap_seen, train_seen, n_raw
        n_raw += 1
        seq = normalize_sequence(raw_seq)
        L = len(seq)
        if L < 32 or L > 2048 or unknown_fraction(seq) > 0.05:
            return
        if 1025 <= L <= 2048:
            extrap_seen += 1
            if len(extrap_res) < EXTRAP_COUNT:
                extrap_res.append(SeqRecord(sid, seq, shard_name))
            else:
                j = int(rng.integers(0, extrap_seen))
                if j < EXTRAP_COUNT:
                    extrap_res[j] = SeqRecord(sid, seq, shard_name)
            return
        if L <= 1022:
            b = bucket_idx(L)
            if b >= 0:
                val_seen[b] += 1
                if len(val_buckets[b]) < VAL_PER_BUCKET:
                    val_buckets[b].append(SeqRecord(sid, seq, shard_name))
                else:
                    j = int(rng.integers(0, val_seen[b]))
                    if j < VAL_PER_BUCKET:
                        val_buckets[b][j] = SeqRecord(sid, seq, shard_name)

            train_seen += 1
            if len(train_res) < train_reservoir_size:
                train_res.append(SeqRecord(sid, seq, shard_name))
            else:
                j = int(rng.integers(0, train_seen))
                if j < train_reservoir_size:
                    train_res[j] = SeqRecord(sid, seq, shard_name)

    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                handle_record(cur_id, "".join(chunks))
            cur_id = line[1:].split()[0]
            chunks = []
            if n_raw > 0 and n_raw % 10_000_000 == 0:
                print(f"[UniRef50] scanned {n_raw:,} records ({time.time() - t0:.1f}s)...", flush=True)
        else:
            chunks.append(line)
    if cur_id is not None:
        handle_record(cur_id, "".join(chunks))
    proc.wait()

    val_all = [r for b in val_buckets for r in b]
    print(
        f"[UniRef50] Done scanning {n_raw:,} records in {time.time() - t0:.1f}s: "
        f"val={len(val_all)}, extrap={len(extrap_res)}, train_pool={len(train_res)}",
        flush=True,
    )
    return val_all, extrap_res, train_res


def _sample_omg_shard(
    args: tuple[str, int, int, int, int],
) -> tuple[list[list[SeqRecord]], list[SeqRecord], list[SeqRecord], int]:
    fp_str, shard_idx, train_per_shard, val_per_bucket_shard, extrap_per_shard = args
    fp = Path(fp_str)
    rng = np.random.default_rng(42 + shard_idx * 1009)
    pf = pq.ParquetFile(fp)
    n_rows = pf.metadata.num_rows
    target_draw = min(n_rows, int(train_per_shard * 1.45) + 8000)
    chosen = set(rng.choice(n_rows, size=target_draw, replace=False).tolist())

    val_b: list[list[SeqRecord]] = [[] for _ in BUCKETS]
    extrap: list[SeqRecord] = []
    train: list[SeqRecord] = []

    row_offset = 0
    for batch in pf.iter_batches(batch_size=65536, columns=["id", "sequence"]):
        n = batch.num_rows
        ids = batch.column(0).to_pylist()
        seqs = batch.column(1).to_pylist()
        for i in range(n):
            if (row_offset + i) not in chosen:
                continue
            raw_seq = seqs[i]
            if not raw_seq:
                continue
            seq = normalize_sequence(str(raw_seq))
            L = len(seq)
            if L < 32 or L > 2048 or unknown_fraction(seq) > 0.05:
                continue
            sid = str(ids[i])
            if 1025 <= L <= 2048:
                if len(extrap) < extrap_per_shard:
                    extrap.append(SeqRecord(sid, seq, fp.name))
            elif L <= 1022:
                b = bucket_idx(L)
                if b >= 0 and len(val_b[b]) < val_per_bucket_shard:
                    val_b[b].append(SeqRecord(sid, seq, fp.name))
                elif len(train) < train_per_shard:
                    train.append(SeqRecord(sid, seq, fp.name))
        row_offset += n
    return val_b, extrap, train, n_rows


def sample_omg_prot50(
    parquet_glob: str,
    train_target_total: int = 6_400_000,
    seed: int = 42,
) -> tuple[list[SeqRecord], list[SeqRecord], list[SeqRecord]]:
    t0 = time.time()
    files = sorted(glob.glob(parquet_glob))
    assert files, f"No parquet files found for {parquet_glob}"
    n_shards = len(files)
    train_per_shard = (train_target_total // n_shards) + 1
    val_per_bucket_shard = (VAL_PER_BUCKET // n_shards) + 25
    extrap_per_shard = (EXTRAP_COUNT // n_shards) + 25

    tasks = [(f, i, train_per_shard, val_per_bucket_shard, extrap_per_shard) for i, f in enumerate(files)]
    val_buckets: list[list[SeqRecord]] = [[] for _ in BUCKETS]
    extrap_all: list[SeqRecord] = []
    train_all: list[SeqRecord] = []
    total_rows = 0

    with ProcessPoolExecutor(max_workers=8) as ex:
        for val_b, extrap, train, nrows in ex.map(_sample_omg_shard, tasks):
            total_rows += nrows
            for b in range(len(BUCKETS)):
                val_buckets[b].extend(val_b[b])
            extrap_all.extend(extrap)
            train_all.extend(train)

    rng = np.random.default_rng(seed)
    val_final: list[SeqRecord] = []
    for b in range(len(BUCKETS)):
        arr = val_buckets[b]
        perm = rng.permutation(len(arr))[:VAL_PER_BUCKET]
        val_final.extend(arr[int(i)] for i in perm)
    perm_e = rng.permutation(len(extrap_all))[:EXTRAP_COUNT]
    extrap_final = [extrap_all[int(i)] for i in perm_e]

    print(
        f"[OMG_prot50] Sampled across {n_shards} shards ({total_rows:,} total rows) in {time.time() - t0:.1f}s: "
        f"val={len(val_final)}, extrap={len(extrap_final)}, train_pool={len(train_all)}",
        flush=True,
    )
    return val_final, extrap_final, train_all


# --- Parallel L2 exact substring matcher ---
_G_BLOCK_BY_PREFIX: dict[str, list[str]] = {}
_G_LONG_BLOCKS: list[str] = []
_G_BLOCK_KMER_TO_IDX: dict[str, list[int]] = {}
_G_MIN_LEN: int = 20


def _init_l2_worker(block_seqs: list[str], min_len: int) -> None:
    global _G_BLOCK_BY_PREFIX, _G_LONG_BLOCKS, _G_BLOCK_KMER_TO_IDX, _G_MIN_LEN
    _G_MIN_LEN = min_len
    _G_BLOCK_BY_PREFIX = {}
    _G_LONG_BLOCKS = []
    _G_BLOCK_KMER_TO_IDX = {}
    for bseq in block_seqs:
        if len(bseq) >= min_len:
            _G_BLOCK_BY_PREFIX.setdefault(bseq[:min_len], []).append(bseq)
            _G_LONG_BLOCKS.append(bseq)
    for b_idx, bseq in enumerate(_G_LONG_BLOCKS):
        for pos in range(0, len(bseq) - min_len + 1):
            km = bseq[pos : pos + min_len]
            _G_BLOCK_KMER_TO_IDX.setdefault(km, []).append(b_idx)


def _l2_chunk_worker(items: list[tuple[str, str]]) -> set[str]:
    hits: set[str] = set()
    min_len = _G_MIN_LEN
    by_prefix = _G_BLOCK_BY_PREFIX
    long_blocks = _G_LONG_BLOCKS
    kmer_to_idx = _G_BLOCK_KMER_TO_IDX
    for cid, cseq in items:
        clen = len(cseq)
        if clen < min_len:
            continue
        found = False
        for pos in range(0, clen - min_len + 1):
            b_list = by_prefix.get(cseq[pos : pos + min_len])
            if b_list:
                for bseq in b_list:
                    if cseq.startswith(bseq, pos):
                        hits.add(cid)
                        found = True
                        break
            if found:
                break
        if found:
            continue
        b_indices = kmer_to_idx.get(cseq[:min_len])
        if b_indices:
            for b_idx in set(b_indices):
                if cseq in long_blocks[b_idx]:
                    hits.add(cid)
                    break
    return hits


def run_fast_firewall(
    candidates: dict[str, str],
    blocklist: dict[str, str],
    threads: int = 24,
) -> tuple[set[str], dict[str, int]]:
    t0 = time.time()
    l1_hits = _l1_exact_and_mtrim(candidates, blocklist)
    remaining = {cid: seq for cid, seq in candidates.items() if cid not in l1_hits}
    print(f"  [Firewall] L1 done ({time.time() - t0:.1f}s): {len(l1_hits):,} hits, {len(remaining):,} remaining", flush=True)

    t1 = time.time()
    items = list(remaining.items())
    chunk_size = max(1, (len(items) + threads * 4 - 1) // (threads * 4))
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    l2_hits: set[str] = set()
    block_seqs = list(blocklist.values())
    with ProcessPoolExecutor(max_workers=threads, initializer=_init_l2_worker, initargs=(block_seqs, 20)) as ex:
        for h in ex.map(_l2_chunk_worker, chunks):
            l2_hits.update(h)
    remaining = {cid: seq for cid, seq in remaining.items() if cid not in l2_hits}
    print(f"  [Firewall] L2 done ({time.time() - t1:.1f}s): {len(l2_hits):,} hits, {len(remaining):,} remaining", flush=True)

    t2 = time.time()
    cfg = DecontamConfig(threads=threads, run_mmseqs=True)
    l3_hits: set[str] = set()
    l4_hits: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="decontam_mmseqs_") as tmp:
        tmp_path = Path(tmp)
        cand_fa = tmp_path / "candidates.fasta"
        block_fa = tmp_path / "blocklist.fasta"
        write_fasta(remaining, cand_fa)
        write_fasta(blocklist, block_fa)

        tf = time.time()
        l3_f, l4_f = _run_mmseqs_pass(cand_fa, block_fa, tmp_path / "fwd", cfg, reverse_roles=False)
        l3_hits.update(l3_f)
        l4_hits.update(l4_f)
        print(f"    [MMseqs2:fwd] done ({time.time() - tf:.1f}s): L3={len(l3_f):,}, L4={len(l4_f):,}", flush=True)

        tr = time.time()
        l3_r, l4_r = _run_mmseqs_pass(block_fa, cand_fa, tmp_path / "rev", cfg, reverse_roles=True)
        l3_hits.update(l3_r)
        l4_hits.update(l4_r)
        print(f"    [MMseqs2:rev] done ({time.time() - tr:.1f}s): L3={len(l3_r):,}, L4={len(l4_r):,}", flush=True)

    print(f"  [Firewall] L3/L4 MMseqs2 done ({time.time() - t2:.1f}s): L3={len(l3_hits):,}, L4={len(l4_hits):,}", flush=True)

    flagged = l1_hits | l2_hits | l3_hits | l4_hits
    summary = {
        "total_flagged": len(flagged),
        "l1_exact_or_mtrim": len(l1_hits),
        "l2_substring": len(l2_hits),
        "l3_mmseqs_homology": len(l3_hits),
        "l4_high_id_local": len(l4_hits),
    }
    return flagged, summary


def dedup_records(records: list[SeqRecord]) -> list[SeqRecord]:
    seen: set[str] = set()
    out: list[SeqRecord] = []
    for r in records:
        h = sha256_seq(r.sequence)
        if h not in seen:
            seen.add(h)
            out.append(r)
    return out


def slice_records_to_tokens(records: list[SeqRecord], target_tokens: int) -> list[SeqRecord]:
    out: list[SeqRecord] = []
    tok = 0
    for r in records:
        out.append(r)
        tok += len(r.sequence) + 2
        if tok >= target_tokens:
            break
    if tok < target_tokens:
        raise RuntimeError(f"Insufficient tokens: got {tok:,} < requested {target_tokens:,}")
    return out


def save_clean_cache(records: list[SeqRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.table(
        {
            "source_id": [r.source_id for r in records],
            "sequence": [r.sequence for r in records],
            "source_shard": [r.source_shard for r in records],
        }
    )
    pq.write_table(tbl, path)


def load_clean_cache(path: Path) -> list[SeqRecord]:
    tbl = pq.read_table(path)
    return [
        SeqRecord(sid, seq, sh)
        for sid, seq, sh in zip(
            tbl.column("source_id").to_pylist(),
            tbl.column("sequence").to_pylist(),
            tbl.column("source_shard").to_pylist(),
        )
    ]


def main() -> None:
    t_start = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    splits_dir = OUT_ROOT / "splits"
    cache_dir = OUT_ROOT / "cache"
    splits_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    blocklist_path = splits_dir / "mlm_val_blocklist.fasta"
    if blocklist_path.exists():
        blocklist = read_fasta(blocklist_path)
        blocklist_sha = sha256_file(blocklist_path)
        print(
            f"[Blocklist] Reusing existing {len(blocklist):,} sequences from {blocklist_path} "
            f"(sha256={blocklist_sha[:16]}...)",
            flush=True,
        )
        train_uniref = None
        train_omg = None
    else:
        val_uniref, extrap_uniref, train_uniref = sample_uniref50(DATA_ROOT / "uniref50" / "uniref50.fasta.gz")
        val_omg, extrap_omg, train_omg = sample_omg_prot50(str(DATA_ROOT / "omg" / "prot50" / "train-*.parquet"))
        val_uniref = dedup_records(val_uniref)
        val_omg = dedup_records(val_omg)
        extrap_uniref = dedup_records(extrap_uniref)
        extrap_omg = dedup_records(extrap_omg)
        blocklist = {}
        for prefix, recs in [
            ("val_uniref50", val_uniref),
            ("val_omg50", val_omg),
            ("extrap_uniref50", extrap_uniref),
            ("extrap_omg50", extrap_omg),
        ]:
            for i, r in enumerate(recs):
                blocklist[f"{prefix}_{i:05d}"] = r.sequence
            write_immutable_partitions(
                recs,
                out_dir=splits_dir / prefix,
                corpus_name=prefix,
                tokens_per_partition=100_000_000,
                shuffle_seed=42,
            )
        write_fasta(blocklist, blocklist_path)
        blocklist_sha = sha256_file(blocklist_path)
        print(f"[Blocklist] Wrote {len(blocklist):,} sequences to {blocklist_path} (sha256={blocklist_sha[:16]}...)", flush=True)

    report: dict = {"val_blocklist_sha256": blocklist_sha, "val_blocklist_sequences": len(blocklist), "corpora": {}}

    for corpus_name in ["uniref50", "omg_prot50"]:
        print(f"\n=== Processing {corpus_name} ===", flush=True)
        cache_path = cache_dir / f"{corpus_name}_clean.parquet"
        fw_summary: dict = {}
        cand_count = 0

        if cache_path.exists():
            clean = load_clean_cache(cache_path)
            print(f"[{corpus_name}] Loaded {len(clean):,} cached clean sequences from {cache_path}", flush=True)
        else:
            if corpus_name == "uniref50":
                raw_pool = train_uniref if train_uniref is not None else sample_uniref50(DATA_ROOT / "uniref50" / "uniref50.fasta.gz")[2]
            else:
                raw_pool = train_omg if train_omg is not None else sample_omg_prot50(str(DATA_ROOT / "omg" / "prot50" / "train-*.parquet"))[2]

            deduped = dedup_records(raw_pool)
            cand_count = len(deduped)
            print(f"[{corpus_name}] Deduped candidate pool: {len(raw_pool):,} -> {len(deduped):,}", flush=True)
            cand_map = {f"c_{i}": r.sequence for i, r in enumerate(deduped)}
            flagged, fw_summary = run_fast_firewall(cand_map, blocklist, threads=24)
            clean = [r for i, r in enumerate(deduped) if f"c_{i}" not in flagged]
            save_clean_cache(clean, cache_path)
            print(f"[{corpus_name}] Cached {len(clean):,} clean sequences to {cache_path}", flush=True)

        total_clean_tokens = sum(len(r.sequence) + 2 for r in clean)
        print(f"[{corpus_name}] Clean pool: {len(clean):,} sequences, {total_clean_tokens:,} tokens", flush=True)

        rng = np.random.default_rng(1337)
        order = rng.permutation(len(clean))
        shuffled = [clean[int(i)] for i in order]

        corpus_report: dict = {
            "candidate_deduped": cand_count or len(clean),
            "firewall": fw_summary,
            "clean_sequences": len(clean),
            "clean_tokens": total_clean_tokens,
            "sets": {},
        }

        for label, target_tok, shard_tok in TARGET_SIZES:
            subset = slice_records_to_tokens(shuffled, target_tok)
            set_name = f"{corpus_name}_{label}"
            set_dir = OUT_ROOT / set_name
            if set_dir.exists():
                shutil.rmtree(set_dir)
            manifest = write_immutable_partitions(
                subset,
                out_dir=set_dir,
                corpus_name=set_name,
                tokens_per_partition=shard_tok,
                shuffle_seed=1337,
                val_blocklist_sha256=blocklist_sha,
            )
            n_parts = len(manifest["partitions"])
            total_seqs = manifest["total_sequences"]
            total_toks = manifest["total_tokens"]
            corpus_report["sets"][label] = {
                "path": str(set_dir),
                "num_partitions": n_parts,
                "total_sequences": total_seqs,
                "total_tokens": total_toks,
            }
            print(
                f"[{set_name}] Wrote {n_parts} shard(s): {total_seqs:,} seqs, {total_toks:,} tokens -> {set_dir}",
                flush=True,
            )

        report["corpora"][corpus_name] = corpus_report

    summary_path = OUT_ROOT / "build_summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll partitions built in {time.time() - t_start:.1f}s! Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
