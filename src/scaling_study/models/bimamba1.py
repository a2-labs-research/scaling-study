"""Bidirectional Mamba-1 with sequence packing, segment-reversal involution, and exact boundary resets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from scaling_study.data.dataloader import PackedBatch
from scaling_study.data.tokenizer import VOCAB_SIZE
from scaling_study.models.esm2 import FeedForward, MLMHead
from scaling_study.models.metal_scan import fused_metal_packed_selective_scan, metal_scan_available

try:
    from causal_conv1d import causal_conv1d_fn as _causal_conv1d_fn
except Exception:
    _causal_conv1d_fn = None

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _selective_scan_fn
except Exception:
    _selective_scan_fn = None


@dataclass
class BiMamba1Config:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 256
    n_layers: int = 9
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: int | None = None
    block_type: str = "pure"  # "pure" | "hybrid" | "shared"
    ffn_type: str = "gelu"
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    activation_checkpointing: bool = False
    use_ref_kernels: bool = False  # Pure-PyTorch fallback for CPU tests & FlopCounterMode verification

    @property
    def d_inner(self) -> int:
        return int(self.expand * self.d_model)

    @property
    def resolved_dt_rank(self) -> int:
        if self.dt_rank is not None:
            return self.dt_rank
        return math.ceil(self.d_model / 16)

    @property
    def d_ff(self) -> int:
        if self.ffn_type == "gelu":
            return 4 * self.d_model
        if self.ffn_type == "swiglu":
            raw = int(round((8.0 / 3.0) * self.d_model))
            return max(64, ((raw + 32) // 64) * 64)
        raise ValueError(f"Unknown ffn_type: {self.ffn_type}")


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


def _build_scan_valid_positions(cu_seqlens: torch.Tensor, valid_len: int) -> tuple[torch.Tensor, int]:
    """Compute indices mapping valid tokens [0..valid_len) into a scan buffer with 1 reset slot between sequences."""
    num_seqs = int(cu_seqlens.numel()) - 1
    if num_seqs <= 1:
        return torch.arange(valid_len, device=cu_seqlens.device, dtype=torch.long), valid_len
    parts: list[torch.Tensor] = []
    shift = 0
    cu_list = cu_seqlens.tolist()
    for i in range(num_seqs):
        s, e = int(cu_list[i]), int(cu_list[i + 1])
        parts.append(torch.arange(s + shift, e + shift, device=cu_seqlens.device, dtype=torch.long))
        shift += 1
    return torch.cat(parts, dim=0), valid_len + (num_seqs - 1)


def _ref_packed_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized per-sequence depthwise causal conv1d + SiLU (exact zero bleed across packed sequences)."""
    # x: (1, d_inner, T_valid), weight: (d_inner, d_conv)
    d_inner, d_conv = weight.shape
    T = x.shape[2]
    if seq_idx is None:
        # Build seq_idx from cu_seqlens
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(device=x.device, dtype=torch.long)
        sidx = torch.repeat_interleave(torch.arange(lengths.numel(), device=x.device, dtype=torch.long), lengths)
    else:
        sidx = seq_idx.reshape(-1)[:T].to(device=x.device, dtype=torch.long)

    # Pad left by (d_conv - 1) with sentinel seq_idx = -1
    x_pad = F.pad(x, (d_conv - 1, 0))
    s_pad = F.pad(sidx, (d_conv - 1, 0), value=-1)

    # w[:, k] corresponds to offset (k - (d_conv - 1)) relative to current position t
    acc = torch.zeros_like(x)
    for k in range(d_conv):
        x_slice = x_pad[:, :, k : k + T]
        same_seq = (s_pad[k : k + T] == sidx).to(x.dtype).view(1, 1, T)
        acc = acc + x_slice * (weight[:, k].view(1, d_inner, 1) * same_seq)
    if bias is not None:
        acc = acc + bias.view(1, d_inner, 1)
    return F.silu(acc)


def _ref_packed_selective_scan(
    u: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    z: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Vectorized O(log T) parallel associative selective SSM scan in FP32 with exact boundary resets."""
    # u, dt, z: (1, d_inner, T_valid); A: (d_inner, d_state); B, C: (1, d_state, T_valid)
    orig_dtype = u.dtype
    u_f = u.float().transpose(1, 2)      # (1, T, d_inner)
    dt_f = dt.float().transpose(1, 2)    # (1, T, d_inner)
    B_f = B.float().transpose(1, 2)      # (1, T, d_state)
    C_f = C.float().transpose(1, 2)      # (1, T, d_state)
    z_f = z.float().transpose(1, 2)      # (1, T, d_inner)
    A_f, D_f = A.float(), D.float()

    T = u_f.shape[1]
    # Transition a[t] = exp(dt[t] * A), input b[t] = dt[t] * B[t] * u[t] -> (1, T, d_inner, d_state)
    a = torch.exp(dt_f.unsqueeze(-1) * A_f.view(1, 1, -1, A_f.shape[1]))
    b = (dt_f * u_f).unsqueeze(-1) * B_f.unsqueeze(2)

    # Zero transition at every sequence start so h[s-1] never bleeds across packed sequences
    starts = cu_seqlens[:-1].to(device=u.device, dtype=torch.long)
    mask = torch.ones((1, T, 1, 1), device=u.device, dtype=torch.float32)
    mask[:, starts, :, :] = 0.0
    a = a * mask

    # Hillis-Steele parallel prefix scan: O(log T) steps
    step = 1
    while step < T:
        a_prev = a[:, :-step]
        b_prev = b[:, :-step]
        a_cur = a[:, step:]
        b_cur = b[:, step:]
        b = torch.cat([b[:, :step], a_cur * b_prev + b_cur], dim=1)
        a = torch.cat([a[:, :step], a_cur * a_prev], dim=1)
        step <<= 1

    y = (b * C_f.unsqueeze(2)).sum(dim=-1) + u_f * D_f.view(1, 1, -1)
    y = y * F.silu(z_f)
    return y.transpose(1, 2).to(orig_dtype)


class PackedMamba1Branch(nn.Module):
    """Single directional Mamba-1 SSM branch supporting packed sequences with exact boundary resets."""

    def __init__(
        self,
        d_model: int,
        d_inner: int,
        d_state: int = 16,
        d_conv: int = 4,
        dt_rank: int | None = None,
        use_ref_kernels: bool = False,
        shared_io: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.d_conv = d_conv
        self.dt_rank = math.ceil(d_model / 16) if dt_rank is None else dt_rank
        self.use_ref_kernels = use_ref_kernels
        self.shared_io = shared_io

        if not shared_io:
            self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
            self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        else:
            self.in_proj = None
            self.out_proj = None

        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        # Standard Mamba-1 dt_proj initialization so softplus(dt_bias) lies in [0.001, 0.1].
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_weight_decay = True  # type: ignore[attr-defined]

        # HiPPO-inspired diagonal A_log (FP32, no weight decay) and skip connection D.
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
        self.D = nn.Parameter(torch.ones(d_inner, dtype=torch.float32))
        self.D._no_weight_decay = True  # type: ignore[attr-defined]

    def forward_from_xz(
        self,
        x_branch: torch.Tensor,
        z_branch: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        valid_pos: torch.Tensor,
        scan_len: int,
    ) -> torch.Tensor:
        # x_branch, z_branch: (1, T_valid, d_inner)
        # causal_conv1d_fn with seq_idx requires channel-last layout: shape (1, d_inner, T_valid) with stride(1)==1.
        x_conv = x_branch.contiguous().transpose(1, 2)
        z_t = z_branch.transpose(1, 2).contiguous()
        conv_w = self.conv1d.weight.squeeze(1)

        use_cuda_kernels = (
            not self.use_ref_kernels
            and x_conv.is_cuda
            and _causal_conv1d_fn is not None
            and _selective_scan_fn is not None
        )

        if use_cuda_kernels:
            u_conv = _causal_conv1d_fn(
                x_conv,
                conv_w,
                bias=self.conv1d.bias,
                seq_idx=seq_idx,
                activation="silu",
            )
            u = u_conv.contiguous()
        else:
            u = _ref_packed_causal_conv1d(x_conv.contiguous(), conv_w, self.conv1d.bias, cu_seqlens, seq_idx)

        # Project SSM parameters from activated u: (1, T_valid, d_inner)
        u_seq = u.transpose(1, 2)
        x_dbl = self.x_proj(u_seq)
        dt_raw, B_seq, C_seq = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        # Compute softplus(dt) in FP32 to guarantee positive, stable discretization steps.
        dt_lin = F.linear(dt_raw.float(), self.dt_proj.weight.float(), self.dt_proj.bias.float())
        dt = F.softplus(dt_lin).transpose(1, 2).contiguous()  # (1, d_inner, T_valid), FP32
        B_t = B_seq.transpose(1, 2).contiguous()               # (1, d_state, T_valid)
        C_t = C_seq.transpose(1, 2).contiguous()               # (1, d_state, T_valid)
        A = -torch.exp(self.A_log.float())                     # (d_inner, d_state), strictly negative FP32
        D_param = self.D.float()

        if use_cuda_kernels:
            num_seqs = int(cu_seqlens.numel()) - 1
            dt_cast = dt.to(u.dtype)
            if num_seqs <= 1:
                y = _selective_scan_fn(u, dt_cast, A, B_t, C_t, D=D_param, z=z_t, delta_softplus=False)
            else:
                # Scatter into (T_valid + K - 1) buffer with exact zero-reset sentinel slots between sequences.
                min_abs_a = max(float(A.detach().abs().min().item()), 1e-4)
                dt_reset = float(min(max(120.0 / min_abs_a, 1000.0), 60000.0))

                u_buf = torch.zeros(1, self.d_inner, scan_len, device=u.device, dtype=u.dtype)
                dt_buf = torch.full((1, self.d_inner, scan_len), dt_reset, device=u.device, dtype=dt_cast.dtype)
                B_buf = torch.zeros(1, self.d_state, scan_len, device=u.device, dtype=B_t.dtype)
                C_buf = torch.zeros(1, self.d_state, scan_len, device=u.device, dtype=C_t.dtype)
                z_buf = torch.zeros(1, self.d_inner, scan_len, device=u.device, dtype=z_t.dtype)

                u_buf[:, :, valid_pos] = u
                dt_buf[:, :, valid_pos] = dt_cast
                B_buf[:, :, valid_pos] = B_t
                C_buf[:, :, valid_pos] = C_t
                z_buf[:, :, valid_pos] = z_t

                y_buf = _selective_scan_fn(u_buf, dt_buf, A, B_buf, C_buf, D=D_param, z=z_buf, delta_softplus=False)
                y = y_buf[:, :, valid_pos]
        elif not self.use_ref_kernels and u.device.type == "mps" and metal_scan_available():
            y = fused_metal_packed_selective_scan(u, dt, A, B_t, C_t, D_param, z_t, cu_seqlens)
        else:
            y = _ref_packed_selective_scan(u, dt, A, B_t, C_t, D_param, z_t, cu_seqlens)

        return y.transpose(1, 2)  # (1, T_valid, d_inner)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        valid_pos: torch.Tensor,
        scan_len: int,
    ) -> torch.Tensor:
        assert self.in_proj is not None and self.out_proj is not None
        xz = self.in_proj(x)
        x_branch, z_branch = xz.chunk(2, dim=-1)
        y = self.forward_from_xz(x_branch, z_branch, cu_seqlens, seq_idx, valid_pos, scan_len)
        return self.out_proj(y)


class BiMamba1Block(nn.Module):
    """Bidirectional Mamba-1 block using within-sequence segment reversal (rev_idx) on packed streams."""

    def __init__(self, cfg: BiMamba1Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

        if cfg.block_type == "shared":
            # LC-PLM BiMamba-S style: shared in_proj & out_proj across forward and reverse scans.
            self.shared_in_proj = nn.Linear(cfg.d_model, 2 * cfg.d_inner, bias=False)
            self.shared_out_proj = nn.Linear(cfg.d_inner, cfg.d_model, bias=False)
            self.fwd = PackedMamba1Branch(
                cfg.d_model, cfg.d_inner, cfg.d_state, cfg.d_conv, cfg.resolved_dt_rank,
                use_ref_kernels=cfg.use_ref_kernels, shared_io=True,
            )
            self.rev = PackedMamba1Branch(
                cfg.d_model, cfg.d_inner, cfg.d_state, cfg.d_conv, cfg.resolved_dt_rank,
                use_ref_kernels=cfg.use_ref_kernels, shared_io=True,
            )
        else:
            self.shared_in_proj = None
            self.shared_out_proj = None
            self.fwd = PackedMamba1Branch(
                cfg.d_model, cfg.d_inner, cfg.d_state, cfg.d_conv, cfg.resolved_dt_rank,
                use_ref_kernels=cfg.use_ref_kernels, shared_io=False,
            )
            self.rev = PackedMamba1Branch(
                cfg.d_model, cfg.d_inner, cfg.d_state, cfg.d_conv, cfg.resolved_dt_rank,
                use_ref_kernels=cfg.use_ref_kernels, shared_io=False,
            )

        if cfg.block_type == "hybrid":
            self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.ffn_type)
        else:
            self.norm2 = None
            self.ffn = None

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        rev_idx: torch.Tensor,
        valid_pos: torch.Tensor,
        scan_len: int,
    ) -> torch.Tensor:
        h = self.norm1(x)
        if self.cfg.block_type == "shared":
            assert self.shared_in_proj is not None and self.shared_out_proj is not None
            xz = self.shared_in_proj(h)
            x_b, z_b = xz.chunk(2, dim=-1)
            y_fwd = self.fwd.forward_from_xz(x_b, z_b, cu_seqlens, seq_idx, valid_pos, scan_len)
            y_rev_flipped = self.rev.forward_from_xz(
                x_b[:, rev_idx, :], z_b[:, rev_idx, :], cu_seqlens, seq_idx, valid_pos, scan_len
            )
            y = self.shared_out_proj((y_fwd + y_rev_flipped[:, rev_idx, :]) * (2.0 ** -0.5))
        else:
            y_fwd = self.fwd(h, cu_seqlens, seq_idx, valid_pos, scan_len)
            y_rev_flipped = self.rev(h[:, rev_idx, :], cu_seqlens, seq_idx, valid_pos, scan_len)
            y = (y_fwd + y_rev_flipped[:, rev_idx, :]) * (2.0 ** -0.5)

        x = x + y
        if self.ffn is not None and self.norm2 is not None:
            x = x + self.ffn(self.norm2(x))
        return x


class BiMamba1Model(nn.Module):
    def __init__(self, cfg: BiMamba1Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([BiMamba1Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = MLMHead(cfg.d_model, cfg.vocab_size, cfg.norm_eps)

        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.decoder.weight = self.token_emb.weight

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and not name.endswith("dt_proj"):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # Residual output projection scaling across depth.
        scale = (2.0 * self.cfg.n_layers) ** -0.5
        for layer in self.layers:
            if layer.shared_out_proj is not None:
                layer.shared_out_proj.weight.data.mul_(scale)
            else:
                layer.fwd.out_proj.weight.data.mul_(scale)
                layer.rev.out_proj.weight.data.mul_(scale)
            if layer.ffn is not None:
                if self.cfg.ffn_type == "gelu":
                    layer.ffn.fc2.weight.data.mul_(scale)
                else:
                    layer.ffn.w_down.weight.data.mul_(scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        rev_idx: torch.Tensor,
        valid_len: int | None = None,
    ) -> torch.Tensor:
        """Forward pass over a packed sequence batch returning logits of shape (1, T_pack, vocab_size)."""
        B, T_pack = input_ids.shape
        assert B == 1, "Packed forward expects batch dim B=1"
        T_valid = int(cu_seqlens[-1].item()) if valid_len is None else valid_len

        x_valid = self.token_emb(input_ids[:, :T_valid])
        seq_valid = seq_idx[:, :T_valid].to(torch.int32).contiguous()
        rev_valid = rev_idx[:T_valid].to(torch.long)
        valid_pos, scan_len = _build_scan_valid_positions(cu_seqlens, T_valid)

        h = x_valid
        for layer in self.layers:
            if self.cfg.activation_checkpointing and self.training:
                h = checkpoint(layer, h, cu_seqlens, seq_valid, rev_valid, valid_pos, scan_len, use_reentrant=False)
            else:
                h = layer(h, cu_seqlens, seq_valid, rev_valid, valid_pos, scan_len)

        h = self.final_norm(h)
        logits_valid = self.lm_head(h)

        if T_valid == T_pack:
            return logits_valid
        logits = torch.zeros(B, T_pack, self.cfg.vocab_size, device=logits_valid.device, dtype=logits_valid.dtype)
        logits[:, :T_valid, :] = logits_valid
        return logits

    def forward_packed(self, batch: PackedBatch) -> torch.Tensor:
        return self.forward(
            input_ids=batch.input_ids,
            cu_seqlens=batch.cu_seqlens,
            seq_idx=batch.seq_idx,
            rev_idx=batch.rev_idx,
            valid_len=batch.valid_len,
        )
