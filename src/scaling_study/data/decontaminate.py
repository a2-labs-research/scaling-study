"""Four-layer sequence decontamination firewall (L1 exact/M-trim, L2 substring, L3 MMseqs2, L4 local span)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from scaling_study.data.tokenizer import normalize_sequence, sha256_mtrim, sha256_seq


@dataclass(frozen=True)
class DecontamConfig:
    min_substring_len: int = 20
    mmseqs_bin: str = "mmseqs"
    mmseqs_sensitivity: float = 7.5
    mmseqs_evalue: float = 1e-3
    mmseqs_max_seqs: int = 10000
    l3_min_seq_id: float = 0.30
    l3_min_cov: float = 0.80
    l4_min_seq_id: float = 0.80
    l4_min_aln_len: int = 30
    threads: int = 8
    run_mmseqs: bool = True


@dataclass
class FirewallResult:
    flagged_ids: set[str] = field(default_factory=set)
    l1_hits: set[str] = field(default_factory=set)
    l2_hits: set[str] = field(default_factory=set)
    l3_hits: set[str] = field(default_factory=set)
    l4_hits: set[str] = field(default_factory=set)

    def summary(self) -> dict[str, int]:
        return {
            "total_flagged": len(self.flagged_ids),
            "l1_exact_or_mtrim": len(self.l1_hits),
            "l2_substring": len(self.l2_hits),
            "l3_mmseqs_homology": len(self.l3_hits),
            "l4_high_id_local": len(self.l4_hits),
        }


def write_fasta(seqs: Mapping[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as fh:
        for seq_id, seq in seqs.items():
            fh.write(f">{seq_id}\n{seq}\n")


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur_id: str | None = None
    chunks: list[str] = []
    with path.open("r", encoding="ascii") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = normalize_sequence("".join(chunks))
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if cur_id is not None:
            seqs[cur_id] = normalize_sequence("".join(chunks))
    return seqs


def _l1_exact_and_mtrim(
    candidates: Mapping[str, str],
    blocklist: Mapping[str, str],
) -> set[str]:
    block_hashes: set[str] = set()
    for seq in blocklist.values():
        block_hashes.add(sha256_seq(seq))
        block_hashes.add(sha256_mtrim(seq))

    hits: set[str] = set()
    for cid, seq in candidates.items():
        if sha256_seq(seq) in block_hashes or sha256_mtrim(seq) in block_hashes:
            hits.add(cid)
    return hits


def _l2_exact_substrings(
    candidates: Mapping[str, str],
    blocklist: Mapping[str, str],
    min_len: int = 20,
) -> set[str]:
    """Bidirectional exact substring containment (block in candidate OR candidate in block) via k-mer seed index."""
    hits: set[str] = set()
    if not candidates or not blocklist:
        return hits

    block_by_prefix: dict[str, list[str]] = {}
    long_blocks: list[str] = []
    for bseq in blocklist.values():
        if len(bseq) >= min_len:
            block_by_prefix.setdefault(bseq[:min_len], []).append(bseq)
            long_blocks.append(bseq)

    block_kmer_to_idx: dict[str, list[int]] = {}
    for b_idx, bseq in enumerate(long_blocks):
        for pos in range(0, len(bseq) - min_len + 1):
            km = bseq[pos : pos + min_len]
            block_kmer_to_idx.setdefault(km, []).append(b_idx)

    for cid, cseq in candidates.items():
        clen = len(cseq)
        if clen < min_len:
            continue
        found = False
        for pos in range(0, clen - min_len + 1):
            km = cseq[pos : pos + min_len]
            b_list = block_by_prefix.get(km)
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

        b_indices = block_kmer_to_idx.get(cseq[:min_len])
        if b_indices:
            for b_idx in set(b_indices):
                if cseq in long_blocks[b_idx]:
                    hits.add(cid)
                    break
    return hits


def _run_mmseqs_pass(
    query_fasta: Path,
    target_fasta: Path,
    work_dir: Path,
    cfg: DecontamConfig,
    reverse_roles: bool = False,
) -> tuple[set[str], set[str]]:
    """Run one directional high-sensitivity MMseqs2 pass and evaluate L3 (cov-mode 0/1/2) and L4."""
    mmseqs_path = shutil.which(cfg.mmseqs_bin)
    if mmseqs_path is None:
        raise FileNotFoundError(f"MMseqs2 binary '{cfg.mmseqs_bin}' not found on PATH")

    q_db = work_dir / "qDB"
    t_db = work_dir / "tDB"
    res_db = work_dir / "resDB"
    tmp_dir = work_dir / "tmp"
    out_m8 = work_dir / "hits.m8"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run([mmseqs_path, "createdb", str(query_fasta), str(q_db)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([mmseqs_path, "createdb", str(target_fasta), str(t_db)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        [
            mmseqs_path,
            "search",
            str(q_db),
            str(t_db),
            str(res_db),
            str(tmp_dir),
            "-s", str(cfg.mmseqs_sensitivity),
            "-e", str(cfg.mmseqs_evalue),
            "--min-seq-id", str(cfg.l3_min_seq_id),
            "-c", "0.0",
            "--alignment-mode", "3",
            "--max-seqs", str(cfg.mmseqs_max_seqs),
            "--threads", str(cfg.threads),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            mmseqs_path,
            "convertalis",
            str(q_db),
            str(t_db),
            str(res_db),
            str(out_m8),
            "--format-output", "query,target,fident,alnlen,qcov,tcov",
            "--threads", str(cfg.threads),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    l3_hits: set[str] = set()
    l4_hits: set[str] = set()
    if out_m8.exists():
        with out_m8.open("r", encoding="ascii") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 6:
                    continue
                q_id, t_id = parts[0], parts[1]
                fident = float(parts[2])
                alnlen = int(parts[3])
                qcov = float(parts[4])
                tcov = float(parts[5])
                cand_id = t_id if reverse_roles else q_id

                # Exact union of cov-modes 0 (both >= min_cov), 1 (target >= min_cov), 2 (query >= min_cov).
                if fident >= cfg.l3_min_seq_id and (qcov >= cfg.l3_min_cov or tcov >= cfg.l3_min_cov):
                    l3_hits.add(cand_id)
                if fident >= cfg.l4_min_seq_id and alnlen >= cfg.l4_min_aln_len:
                    l4_hits.add(cand_id)

    return l3_hits, l4_hits


def run_firewall(
    candidates: Mapping[str, str],
    blocklist: Mapping[str, str],
    cfg: DecontamConfig | None = None,
    bidirectional_mmseqs: bool = True,
) -> FirewallResult:
    """Run the full 4-layer decontamination firewall returning flagged candidate IDs per layer."""
    cfg = cfg or DecontamConfig()
    res = FirewallResult()
    if not candidates or not blocklist:
        return res

    res.l1_hits = _l1_exact_and_mtrim(candidates, blocklist)
    remaining = {cid: seq for cid, seq in candidates.items() if cid not in res.l1_hits}

    res.l2_hits = _l2_exact_substrings(remaining, blocklist, min_len=cfg.min_substring_len)
    remaining = {cid: seq for cid, seq in remaining.items() if cid not in res.l2_hits}

    if cfg.run_mmseqs and remaining:
        with tempfile.TemporaryDirectory(prefix="decontam_mmseqs_") as tmp:
            tmp_path = Path(tmp)
            cand_fa = tmp_path / "candidates.fasta"
            block_fa = tmp_path / "blocklist.fasta"
            write_fasta(remaining, cand_fa)
            write_fasta(blocklist, block_fa)

            l3_fwd, l4_fwd = _run_mmseqs_pass(cand_fa, block_fa, tmp_path / "fwd", cfg, reverse_roles=False)
            res.l3_hits.update(l3_fwd)
            res.l4_hits.update(l4_fwd)

            if bidirectional_mmseqs:
                l3_rev, l4_rev = _run_mmseqs_pass(block_fa, cand_fa, tmp_path / "rev", cfg, reverse_roles=True)
                res.l3_hits.update(l3_rev)
                res.l4_hits.update(l4_rev)

    res.flagged_ids = res.l1_hits | res.l2_hits | res.l3_hits | res.l4_hits
    return res
