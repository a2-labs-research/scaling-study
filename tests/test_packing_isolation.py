"""M0 Gate: Verify exact packed vs. independent parity and zero cross-sequence leakage for BiMamba-1 & ESM-2."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scaling_study.data.dataloader import build_packed_batch
from scaling_study.data.tokenizer import encode_sequence
from scaling_study.models.bimamba1 import BiMamba1Config, BiMamba1Model
from scaling_study.models.esm2 import ESM2Config, ESM2Model


def _make_sample_seqs() -> list[np.ndarray]:
    s1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE"
    s2 = "GSDKIWHFNGTYELVKRPNQATSCMVLDEHIKFGYWPTRAQSNLVDKME"
    s3 = "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
    return [encode_sequence(s) for s in (s1, s2, s3)]


@pytest.mark.parametrize("pad_extra", [0, 37])
def test_rev_idx_involution_and_pack_structure(pad_extra: int) -> None:
    seqs = _make_sample_seqs()
    rng = np.random.default_rng(7)
    valid_total = sum(len(s) for s in seqs)
    batch = build_packed_batch(seqs, rng, pack_max_tokens=valid_total + pad_extra)
    T = batch.input_ids.shape[1]
    assert batch.valid_len == valid_total
    assert T == valid_total + pad_extra
    # rev_idx must be an exact involution: rev_idx[rev_idx] == arange(T)
    assert torch.equal(batch.rev_idx[batch.rev_idx], torch.arange(T, dtype=torch.long))
    # Trailing pad slots stay fixed at the tail and never map into valid range
    if pad_extra > 0:
        assert torch.equal(batch.rev_idx[valid_total:], torch.arange(valid_total, T, dtype=torch.long))


@pytest.mark.parametrize("arch", ["esm2", "bimamba_pure", "bimamba_hybrid", "bimamba_shared"])
@pytest.mark.parametrize("pad_extra", [0, 29])
def test_packed_matches_unpacked_forward_and_backward(arch: str, pad_extra: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    seqs = _make_sample_seqs()
    valid_total = sum(len(s) for s in seqs)

    if arch == "esm2":
        model = ESM2Model(ESM2Config(d_model=64, n_layers=2, n_heads=4)).to(device).eval()
    elif arch == "bimamba_pure":
        model = BiMamba1Model(BiMamba1Config(d_model=64, n_layers=2, expand=2, block_type="pure")).to(device).eval()
    elif arch == "bimamba_hybrid":
        model = BiMamba1Model(BiMamba1Config(d_model=64, n_layers=2, expand=1, block_type="hybrid")).to(device).eval()
    else:
        model = BiMamba1Model(BiMamba1Config(d_model=64, n_layers=2, expand=2, block_type="shared")).to(device).eval()

    # Build a single packed batch (no random masking so inputs are exact).
    batch_packed = build_packed_batch(
        seqs, np.random.default_rng(0), pack_max_tokens=valid_total + pad_extra, mask_prob=0.0
    ).to(device)
    # Build independent single-sequence batches with the EXACT same input_ids slices.
    indep_batches = []
    cu = batch_packed.cu_seqlens.tolist()
    for i in range(len(seqs)):
        s, e = cu[i], cu[i + 1]
        sub_toks = batch_packed.input_ids[0, s:e].cpu().numpy().astype(np.uint8)
        b_i = build_packed_batch([sub_toks], np.random.default_rng(0), mask_prob=0.0).to(device)
        b_i.input_ids = batch_packed.input_ids[:, s:e].clone()
        indep_batches.append(b_i)

    # Forward + backward on packed batch (mean-normalized per sequence to reflect real MLM loss scale).
    model.zero_grad(set_to_none=True)
    logits_packed = model.forward_packed(batch_packed)
    weights = [0.7, 1.3, 0.9]
    loss_packed = sum(weights[i] * logits_packed[:, cu[i] : cu[i + 1], :].mean() for i in range(len(seqs)))
    loss_packed.backward()
    grads_packed = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Forward + backward independently per sequence.
    model.zero_grad(set_to_none=True)
    logits_indep = []
    loss_indep = torch.tensor(0.0, device=device)
    for i, b_i in enumerate(indep_batches):
        lg = model.forward_packed(b_i)
        logits_indep.append(lg)
        loss_indep = loss_indep + weights[i] * lg.mean()
    loss_indep.backward()
    grads_indep = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # 1) Exact forward parity (< 1e-5 in FP32)
    for i in range(len(seqs)):
        diff = (logits_packed[:, cu[i] : cu[i + 1], :] - logits_indep[i]).abs().max().item()
        assert diff < 1e-5, f"{arch} (pad={pad_extra}) seq {i} forward diff {diff:.2e} >= 1e-5"

    # 2) Exact backward parameter gradient parity (< 1e-5 in FP32)
    for name, gp in grads_packed.items():
        gi = grads_indep[name]
        assert torch.isfinite(gp).all(), f"{arch}: non-finite grad in {name}"
        gdiff = (gp - gi).abs().max().item()
        assert gdiff < 1e-5, f"{arch} (pad={pad_extra}) grad diff in {name}: {gdiff:.2e} >= 1e-5"


@pytest.mark.parametrize("arch", ["esm2", "bimamba_pure", "bimamba_shared"])
def test_zero_cross_sequence_gradient_leakage_both_directions(arch: str) -> None:
    """Assert d(loss on seq_B)/d(emb of seq_A) == 0 AND d(loss on seq_A)/d(emb of seq_C) == 0 (tests fwd & rev scans)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(99)
    seqs = _make_sample_seqs()

    if arch == "esm2":
        model = ESM2Model(ESM2Config(d_model=64, n_layers=2, n_heads=4)).to(device).eval()
    elif arch == "bimamba_pure":
        model = BiMamba1Model(BiMamba1Config(d_model=64, n_layers=2, expand=2, block_type="pure")).to(device).eval()
    else:
        model = BiMamba1Model(BiMamba1Config(d_model=64, n_layers=2, expand=2, block_type="shared")).to(device).eval()

    batch = build_packed_batch(seqs, np.random.default_rng(1), pack_max_tokens=sum(len(s) for s in seqs) + 16, mask_prob=0.0).to(device)
    cu = batch.cu_seqlens.tolist()

    # Hook embedding output to capture exact per-token input gradients.
    emb_holder: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        out.retain_grad()
        emb_holder.append(out)
        return out

    handle = model.token_emb.register_forward_hook(_hook)
    try:
        # Check forward isolation: loss strictly on seq 1 -> grad on seq 0 and seq 2 must be 0.
        model.zero_grad(set_to_none=True)
        logits = model.forward_packed(batch)
        logits[:, cu[1] : cu[2], :].pow(2).sum().backward()
        g_emb = emb_holder[-1].grad
        assert g_emb is not None
        assert g_emb[:, cu[0] : cu[1], :].abs().max().item() == 0.0, f"{arch}: forward bleed from seq 0 into seq 1!"
        assert g_emb[:, cu[2] : cu[3], :].abs().max().item() == 0.0, f"{arch}: reverse bleed from seq 2 into seq 1!"

        # Check reverse isolation: loss strictly on seq 0 -> grad on seq 1 and seq 2 must be 0.
        model.zero_grad(set_to_none=True)
        logits = model.forward_packed(batch)
        logits[:, cu[0] : cu[1], :].pow(2).sum().backward()
        g_emb2 = emb_holder[-1].grad
        assert g_emb2 is not None
        assert g_emb2[:, cu[1] : cu[3], :].abs().max().item() == 0.0, f"{arch}: reverse bleed from seq 1/2 into seq 0!"
    finally:
        handle.remove()
