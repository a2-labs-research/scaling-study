"""Pre-LN RoPE ESM-2 Transformer supporting sequence packing with per-sequence RoPE resets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from scaling_study.data.dataloader import PackedBatch
from scaling_study.data.tokenizer import VOCAB_SIZE

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except Exception:
    _flash_attn_varlen_func = None


@dataclass
class ESM2Config:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 256
    n_layers: int = 10
    n_heads: int = 4
    ffn_type: str = "gelu"  # "gelu" (4*d) | "swiglu" (round64(8/3*d))
    norm_eps: float = 1e-5
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    activation_checkpointing: bool = False

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        return self.d_model // self.n_heads

    @property
    def d_ff(self) -> int:
        if self.ffn_type == "gelu":
            return 4 * self.d_model
        if self.ffn_type == "swiglu":
            raw = int(round((8.0 / 3.0) * self.d_model))
            return max(64, ((raw + 32) // 64) * 64)
        raise ValueError(f"Unknown ffn_type: {self.ffn_type}")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_packed_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (1, n_heads, T, d_head); cos, sin: (1, 1, T, d_head)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot.to(q.dtype), k_rot.to(k.dtype)


class PackedMultiHeadAttention(nn.Module):
    def __init__(self, cfg: ESM2Config) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        attn_mask: torch.Tensor | None,
        max_seqlen: int,
    ) -> torch.Tensor:
        # x: (1, T_valid, d_model)
        B, T, D = x.shape
        qkv = self.qkv_proj(x).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, d_h)

        q_h = q.transpose(1, 2)  # (B, H, T, d_h)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        q_h, k_h = apply_packed_rope(q_h, k_h, cos, sin)

        if (
            _flash_attn_varlen_func is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and B == 1
        ):
            out = _flash_attn_varlen_func(
                q_h.transpose(1, 2).squeeze(0).contiguous(),
                k_h.transpose(1, 2).squeeze(0).contiguous(),
                v_h.transpose(1, 2).squeeze(0).contiguous(),
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                dropout_p=0.0,
                causal=False,
            ).view(1, T, D)
        elif cu_seqlens.numel() <= 2:
            out = F.scaled_dot_product_attention(
                q_h, k_h, v_h, attn_mask=None, dropout_p=0.0, is_causal=False
            )
            out = out.transpose(1, 2).contiguous().view(B, T, D)
        else:
            # Exact O(sum L_i^2) packed attention using native Flash/MemEfficient SDPA per sequence segment.
            cu_list = cu_seqlens.tolist()
            seg_outs: list[torch.Tensor] = []
            for i in range(len(cu_list) - 1):
                s, e = int(cu_list[i]), int(cu_list[i + 1])
                seg = F.scaled_dot_product_attention(
                    q_h[:, :, s:e, :],
                    k_h[:, :, s:e, :],
                    v_h[:, :, s:e, :],
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                )
                seg_outs.append(seg)
            out = torch.cat(seg_outs, dim=2).transpose(1, 2).contiguous().view(B, T, D)

        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, ffn_type: str = "gelu") -> None:
        super().__init__()
        self.ffn_type = ffn_type
        if ffn_type == "gelu":
            self.fc1 = nn.Linear(d_model, d_ff, bias=True)
            self.fc2 = nn.Linear(d_ff, d_model, bias=True)
        elif ffn_type == "swiglu":
            self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, d_model, bias=False)
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "gelu":
            return self.fc2(F.gelu(self.fc1(x)))
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class ESM2Block(nn.Module):
    def __init__(self, cfg: ESM2Config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = PackedMultiHeadAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.ffn_type)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        attn_mask: torch.Tensor | None,
        max_seqlen: int,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, cu_seqlens, attn_mask, max_seqlen)
        x = x + self.ffn(self.norm2(x))
        return x


class MLMHead(nn.Module):
    """Canonical ESM-2 masked language modeling head."""

    def __init__(self, d_model: int, vocab_size: int, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.dense = nn.Linear(d_model, d_model, bias=True)
        self.norm = nn.LayerNorm(d_model, eps=norm_eps)
        self.decoder = nn.Linear(d_model, vocab_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.norm(F.gelu(self.dense(x))))


class ESM2Model(nn.Module):
    def __init__(self, cfg: ESM2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([ESM2Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = MLMHead(cfg.d_model, cfg.vocab_size, cfg.norm_eps)

        inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, cfg.d_head, 2, dtype=torch.float32) / cfg.d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.decoder.weight = self.token_emb.weight

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # Residual output projection scaling for deep stability.
        scale = (2.0 * self.cfg.n_layers) ** -0.5
        for layer in self.layers:
            layer.attn.out_proj.weight.data.mul_(scale)
            if self.cfg.ffn_type == "gelu":
                layer.ffn.fc2.weight.data.mul_(scale)
            else:
                layer.ffn.w_down.weight.data.mul_(scale)

    def _compute_rope(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: (1, T_valid)
        freqs = pos_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)  # (1, T_valid, d_head)
        return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

    def forward(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        pos_ids: torch.Tensor,
        valid_len: int | None = None,
    ) -> torch.Tensor:
        """Forward pass over a packed sequence batch returning logits of shape (1, T_pack, vocab_size)."""
        B, T_pack = input_ids.shape
        assert B == 1, "Packed forward expects batch dim B=1"
        T_valid = int(cu_seqlens[-1].item()) if valid_len is None else valid_len

        x_valid = self.token_emb(input_ids[:, :T_valid])
        pos_valid = pos_ids[:, :T_valid]
        seq_valid = seq_idx[:, :T_valid]
        cos, sin = self._compute_rope(pos_valid)

        num_seqs = int(cu_seqlens.numel()) - 1
        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()) if num_seqs > 0 else T_valid
        attn_mask = None

        h = x_valid
        for layer in self.layers:
            if self.cfg.activation_checkpointing and self.training:
                h = checkpoint(layer, h, cos, sin, cu_seqlens, attn_mask, max_seqlen, use_reentrant=False)
            else:
                h = layer(h, cos, sin, cu_seqlens, attn_mask, max_seqlen)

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
            pos_ids=batch.pos_ids,
            valid_len=batch.valid_len,
        )
