"""M0 Gate: Verify 4-layer decontamination, immutable partitions, post-build audit, exposure.json & smoke training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scaling_study.data.build_partitions import (
    SeqRecord,
    filter_and_decontaminate_records,
    sha256_file,
    write_immutable_partitions,
)
from scaling_study.data.dataloader import PartitionPackedStream, build_packed_batch
from scaling_study.data.decontaminate import DecontamConfig, write_fasta
from scaling_study.data.export_exposure import export_seen_sequences
from scaling_study.data.tokenizer import encode_sequence
from scaling_study.data.verify_val_decontam import verify_corpus_partitions
from scaling_study.eval.filter_eval_set import filter_eval_against_exposure
from scaling_study.models.bimamba1 import BiMamba1Config, BiMamba1Model
from scaling_study.models.esm2 import ESM2Config, ESM2Model
from scaling_study.train.trainer import TrainConfig, run_fixed_flop_training


def _random_protein(rng: np.random.Generator, length: int) -> str:
    aas = np.array(list("LAGVSERTIDPKQNFYMHWC"))
    return "".join(rng.choice(aas, size=length))


def test_four_layer_firewall_partitions_and_exposure_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)

    # Create 2 held-out validation sequences.
    val_seq_1 = "M" + _random_protein(rng, 79)
    val_seq_2 = _random_protein(rng, 60)
    val_fasta = tmp_path / "mlm_val_blocklist.fasta"
    write_fasta({"val_1": val_seq_1, "val_2": val_seq_2}, val_fasta)

    # Create synthetic training records containing deliberate leaks for every layer + clean sequences.
    clean_records = [SeqRecord(f"clean_{i}", _random_protein(rng, 64), "shard0") for i in range(40)]
    # L1 exact + M-trimmed leak
    leak_l1_exact = SeqRecord("leak_l1_exact", val_seq_1, "shard0")
    leak_l1_mtrim = SeqRecord("leak_l1_mtrim", val_seq_1[1:], "shard0")
    # L2 verbatim substring leak (val_seq_2 embedded inside a longer multi-domain training protein)
    leak_l2_domain = SeqRecord("leak_l2_domain", _random_protein(rng, 30) + val_seq_2 + _random_protein(rng, 30), "shard0")
    # L3 homology leak (~75% identical mutant of val_seq_2)
    mut_list = list(val_seq_2)
    for pos in range(0, len(mut_list), 5):
        mut_list[pos] = "A" if mut_list[pos] != "A" else "G"
    leak_l3_homolog = SeqRecord("leak_l3_homolog", "".join(mut_list), "shard0")

    raw_records = clean_records + [leak_l1_exact, leak_l1_mtrim, leak_l2_domain, leak_l3_homolog]
    decontam_cfg = DecontamConfig(threads=2, run_mmseqs=True)

    kept, stats = filter_and_decontaminate_records(
        iter(raw_records),
        val_blocklist_path=val_fasta,
        min_len_aa=32,
        max_len_aa=1022,
        decontam_cfg=decontam_cfg,
    )
    kept_ids = {r.source_id for r in kept}
    assert "leak_l1_exact" not in kept_ids
    assert "leak_l1_mtrim" not in kept_ids
    assert "leak_l2_domain" not in kept_ids
    assert "leak_l3_homolog" not in kept_ids
    assert len(kept) == len(clean_records), f"Expected all clean records kept, stats={stats}"

    # Write immutable partitions (~600 tokens/partition -> multiple numbered partitions).
    corpus_dir = tmp_path / "partitions" / "synth"
    manifest = write_immutable_partitions(
        kept,
        out_dir=corpus_dir,
        corpus_name="synth",
        tokens_per_partition=600,
        shuffle_seed=1337,
        val_blocklist_sha256=sha256_file(val_fasta),
    )
    assert len(manifest["partitions"]) >= 3

    # Independent post-build audit must pass with strictly 0 residual hits.
    audit = verify_corpus_partitions(corpus_dir, val_fasta, decontam_cfg=decontam_cfg)
    assert audit["status"] == "PASS"
    assert audit["residual_hits"]["total_flagged"] == 0

    # Mini fixed-FLOP smoke training run for BOTH ESM-2 and BiMamba-1, checking exposure.json round-trip.
    val_batch = build_packed_batch(
        [encode_sequence(val_seq_1), encode_sequence(val_seq_2)], np.random.default_rng(0)
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for name, model in [
        ("esm2", ESM2Model(ESM2Config(d_model=64, n_layers=2, n_heads=4))),
        ("bimamba1", BiMamba1Model(BiMamba1Config(d_model=64, n_layers=2, expand=2, block_type="pure"))),
    ]:
        stream = PartitionPackedStream(corpus_dir, pack_max_tokens=256, mask_seed=0)
        run_dir = tmp_path / "runs" / name
        summary = run_fixed_flop_training(
            model=model,
            cfg=TrainConfig(
                target_flops=5e8,
                global_batch_tokens=512,
                lr=1e-3,
                device=device,
                log_interval_steps=1,
                val_interval_frac=0.5,
                seed=0,
            ),
            train_stream=stream,
            run_dir=run_dir,
            val_batches=[val_batch],
        )
        assert summary["flops_cumulative"] >= 5e8
        assert (run_dir / "exposure.json").exists()
        assert (run_dir / "final.pt").exists()
        assert (run_dir / "telemetry.jsonl").exists()

        # Verify exact round-trip reconstruction from exposure.json.
        exp = json.loads((run_dir / "exposure.json").read_text(encoding="utf-8"))
        seen_fa = tmp_path / f"{name}_seen.fasta"
        seen_seqs = export_seen_sequences(run_dir / "exposure.json", corpus_dir, seen_fa, verify_hash=True)
        assert len(seen_seqs) == exp["total_sequences_seen"]
        assert len(seen_seqs) > 0

        # Verify deferred downstream eval filtering removes any seen sequence and keeps unseen ones.
        sample_seen_seq = next(iter(seen_seqs.values()))
        unseen_eval_seq = _random_protein(rng, 70)
        clean_eval, report = filter_eval_against_exposure(
            eval_sequences={"leaked_eval": sample_seen_seq, "fresh_eval": unseen_eval_seq},
            exposure_json_path=run_dir / "exposure.json",
            corpus_dir=corpus_dir,
            decontam_cfg=decontam_cfg,
        )
        assert "leaked_eval" not in clean_eval
        assert "fresh_eval" in clean_eval
        assert report["eval_contaminated"] == 1
