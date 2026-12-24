"""M0 Gate: Verify ESM-2 and BiMamba-1 non-embedding parameters match within <= 3% across S1..S8."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scaling_study.models.bimamba1 import BiMamba1Model
from scaling_study.models.esm2 import ESM2Model
from scaling_study.models.flops import count_non_embedding_params, load_scale_configs

MODELS_YAML = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"


def _all_scales() -> list[str]:
    raw = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))
    return list(raw["scales"].keys())


@pytest.mark.parametrize("scale_tag", _all_scales())
def test_non_embedding_param_matching_within_3pct(scale_tag: str) -> None:
    esm_cfg, mamba_cfg = load_scale_configs(MODELS_YAML, scale_tag)
    # Build on meta device so S7/S8 (150M-300M) verify instantaneously with zero RAM usage.
    with torch.device("meta"):
        esm = ESM2Model(esm_cfg)
        mamba = BiMamba1Model(mamba_cfg)
    n_esm = count_non_embedding_params(esm)
    n_mamba = count_non_embedding_params(mamba)
    rel_diff = abs(n_mamba - n_esm) / n_esm
    assert rel_diff <= 0.03, (
        f"Scale {scale_tag}: ESM-2={n_esm:,} vs BiMamba-1={n_mamba:,} (diff={rel_diff:.2%} > 3%)"
    )


import torch
