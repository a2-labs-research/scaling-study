"""Future downstream helper: filter any downstream eval set against a checkpoint's exact seen training partitions."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Mapping

from scaling_study.data.decontaminate import DecontamConfig, FirewallResult, run_firewall
from scaling_study.data.export_exposure import export_seen_sequences


def filter_eval_against_exposure(
    eval_sequences: Mapping[str, str],
    exposure_json_path: Path,
    corpus_dir: Path,
    decontam_cfg: DecontamConfig | None = None,
    out_report_path: Path | None = None,
) -> tuple[dict[str, str], dict]:
    """Return strictly unseen eval sequences (removing any L1-L4 match against the run's seen training partitions)."""
    with tempfile.TemporaryDirectory(prefix="exposure_export_") as tmp:
        seen_fasta = Path(tmp) / "seen_train.fasta"
        seen_seqs = export_seen_sequences(exposure_json_path, corpus_dir, seen_fasta, verify_hash=True)

    fw: FirewallResult = run_firewall(
        candidates=eval_sequences,
        blocklist=seen_seqs,
        cfg=decontam_cfg,
        bidirectional_mmseqs=True,
    )
    clean_eval = {eid: seq for eid, seq in eval_sequences.items() if eid not in fw.flagged_ids}
    report = {
        "eval_total": len(eval_sequences),
        "eval_clean": len(clean_eval),
        "eval_contaminated": len(fw.flagged_ids),
        "contaminated_fraction": round(len(fw.flagged_ids) / max(len(eval_sequences), 1), 6),
        "layers": fw.summary(),
        "train_seen_sequences": len(seen_seqs),
    }
    if out_report_path is not None:
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        out_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return clean_eval, report
