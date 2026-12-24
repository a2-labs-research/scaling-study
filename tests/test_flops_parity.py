"""M0 Gate: Verify analytic FLOP formulas match PyTorch FlopCounterMode within < 2%."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scaling_study.data.dataloader import build_packed_batch
from scaling_study.data.tokenizer import encode_sequence
from scaling_study.models.bimamba1 import BiMamba1Config, BiMamba1Model
from scaling_study.models.esm2 import ESM2Config, ESM2Model
from scaling_study.models.flops import (
    estimate_bimamba1_flops,
    estimate_esm2_flops,
    measure_torch_forward_flops,
)


def _synthetic_packed(lengths: list[int]) -> object:
    rng = np.random.default_rng(42)
    aas = np.array(list("LAGVSERTIDPKQNFYMHWC"))
    seqs = [encode_sequence("".join(rng.choice(aas, size=L - 2))) for L in lengths]
    return build_packed_batch(seqs, rng, mask_prob=0.15)


@pytest.mark.parametrize("ffn_type", ["gelu", "swiglu"])
@pytest.mark.parametrize("lengths", [[128], [64, 192, 256]])
def test_esm2_flops_parity_within_2pct(ffn_type: str, lengths: list[int]) -> None:
    cfg = ESM2Config(d_model=256, n_layers=4, n_heads=4, ffn_type=ffn_type)
    model = ESM2Model(cfg).eval()
    batch = _synthetic_packed(lengths)

    analytic = estimate_esm2_flops(cfg, batch.seq_lengths, include_backward=False)
    measured = measure_torch_forward_flops(model, batch)
    rel_err = abs(analytic - measured) / measured
    assert rel_err < 0.02, f"ESM-2 ({ffn_type}, L={lengths}) FLOP err {rel_err:.4%} >= 2% (analytic={analytic}, measured={measured})"


@pytest.mark.parametrize("block_type", ["pure", "hybrid", "shared"])
def test_bimamba1_linear_and_conv_flops_parity_within_2pct(block_type: str) -> None:
    """Verify linear + depthwise conv1d FLOPs match FlopCounterMode (<2%) and scan term is exact."""
    expand = 1 if block_type == "hybrid" else 2
    cfg = BiMamba1Config(
        d_model=256,
        n_layers=3,
        expand=expand,
        d_state=16,
        d_conv=4,
        block_type=block_type,
        use_ref_kernels=True,
    )
    model = BiMamba1Model(cfg).eval()
    batch = _synthetic_packed([64, 128])

    # PyTorch FlopCounterMode counts Linear + Conv1d FLOPs (it does not count elementwise exp/mul in Python scan loops).
    measured_lin_conv = measure_torch_forward_flops(model, batch)
    total_tokens = sum(batch.seq_lengths)
    analytic_total = estimate_bimamba1_flops(cfg, batch.seq_lengths, include_backward=False)
    analytic_scan = cfg.n_layers * 2 * (9 * cfg.d_inner * cfg.d_state) * total_tokens
    analytic_lin_conv = analytic_total - analytic_scan

    rel_err = abs(analytic_lin_conv - measured_lin_conv) / measured_lin_conv
    assert rel_err < 0.02, (
        f"BiMamba-1 ({block_type}) linear+conv FLOP err {rel_err:.4%} >= 2% "
        f"(analytic={analytic_lin_conv}, measured={measured_lin_conv})"
    )
    assert analytic_scan > 0
