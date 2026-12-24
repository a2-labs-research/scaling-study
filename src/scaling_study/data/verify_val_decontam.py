"""Independent post-build audit: decode binary uint8 partition shards and assert 0 hits vs val blocklist."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scaling_study.data.build_partitions import sha256_file
from scaling_study.data.decontaminate import DecontamConfig, FirewallResult, read_fasta, run_firewall
from scaling_study.data.tokenizer import decode_tokens, sha256_seq


def decode_partition_sequences(part_dir: Path) -> dict[str, str]:
    """Decode every sequence directly from binary tokens.bin + offsets.bin."""
    tokens = np.memmap(part_dir / "tokens.bin", dtype=np.uint8, mode="r")
    offsets = np.fromfile(part_dir / "offsets.bin", dtype=np.uint64)
    part_id = part_dir.name
    seqs: dict[str, str] = {}
    for i in range(len(offsets) - 1):
        start, end = int(offsets[i]), int(offsets[i + 1])
        seqs[f"{part_id}:{i}"] = decode_tokens(tokens[start:end])
    return seqs


def verify_corpus_partitions(
    corpus_dir: Path,
    val_blocklist_path: Path,
    decontam_cfg: DecontamConfig | None = None,
) -> dict:
    """Verify checksums, index ledger alignment, and strictly zero L1-L4 leakage against val blocklist."""
    manifest_path = corpus_dir / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    blocklist = read_fasta(val_blocklist_path)
    blocklist_sha = sha256_file(val_blocklist_path)

    all_decoded: dict[str, str] = {}
    for pmeta in manifest["partitions"]:
        pdir = corpus_dir / pmeta["partition_id"]
        assert sha256_file(pdir / "tokens.bin") == pmeta["tokens_sha256"], f"tokens.bin checksum mismatch in {pdir}"
        assert sha256_file(pdir / "offsets.bin") == pmeta["offsets_sha256"], f"offsets.bin checksum mismatch in {pdir}"
        assert sha256_file(pdir / "index.parquet") == pmeta["index_sha256"], f"index.parquet checksum mismatch in {pdir}"

        decoded = decode_partition_sequences(pdir)
        tbl = pq.read_table(pdir / "index.parquet", columns=["local_idx", "seq_sha256"])
        assert tbl.num_rows == len(decoded) == pmeta["num_sequences"], f"row count mismatch in {pdir}"
        idx_hashes = tbl.column("seq_sha256").to_pylist()
        for local_i, expected_h in enumerate(idx_hashes):
            got_h = sha256_seq(decoded[f"{pmeta['partition_id']}:{local_i}"])
            assert got_h == expected_h, f"Ledger hash mismatch at {pmeta['partition_id']}:{local_i}"

        all_decoded.update(decoded)

    fw: FirewallResult = run_firewall(all_decoded, blocklist, cfg=decontam_cfg, bidirectional_mmseqs=True)
    summary = fw.summary()
    if summary["total_flagged"] != 0:
        raise AssertionError(f"POST-BUILD AUDIT FAILED: detected {summary} residual hits against {val_blocklist_path}")

    audit = {
        "corpus": manifest["corpus"],
        "corpus_manifest_sha256": sha256_file(manifest_path),
        "val_blocklist_sha256": blocklist_sha,
        "verified_partitions": len(manifest["partitions"]),
        "verified_sequences": len(all_decoded),
        "residual_hits": summary,
        "status": "PASS",
    }
    (corpus_dir / "val_audit_manifest.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
