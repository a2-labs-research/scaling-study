"""Canonical 33-token ESM-2 protein alphabet and sequence normalization utilities."""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

# Exact 33-token ESM-2 alphabet (matches facebook/esm2_*).
ESM2_TOKENS: tuple[str, ...] = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D",
    "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C",
    "X", "B", "U", "Z", "O", ".", "-",
    "<null_1>",
    "<mask>",
)

TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(ESM2_TOKENS)}
ID_TO_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(ESM2_TOKENS)}

VOCAB_SIZE: int = len(ESM2_TOKENS)  # 33
CLS_ID: int = TOKEN_TO_ID["<cls>"]    # 0
PAD_ID: int = TOKEN_TO_ID["<pad>"]    # 1
EOS_ID: int = TOKEN_TO_ID["<eos>"]    # 2
UNK_ID: int = TOKEN_TO_ID["<unk>"]    # 3
X_ID: int = TOKEN_TO_ID["X"]          # 24
MASK_ID: int = TOKEN_TO_ID["<mask>"]  # 32

# 20 canonical amino acid IDs (indices 4..23 inclusive), used for 10% random-AA MLM substitution.
CANONICAL_AA_IDS: np.ndarray = np.arange(4, 24, dtype=np.int64)
SPECIAL_IDS: frozenset[int] = frozenset({CLS_ID, PAD_ID, EOS_ID, UNK_ID, MASK_ID, TOKEN_TO_ID["<null_1>"]})
VALID_RESIDUE_CHARS: frozenset[str] = frozenset(ESM2_TOKENS[4:31])  # L..C, X, B, U, Z, O, ., -

# Fast ASCII lookup table (128 bytes) mapping ASCII ord -> token id (unknown chars -> X_ID).
_ASCII_LUT = np.full(128, X_ID, dtype=np.uint8)
for _ch in VALID_RESIDUE_CHARS:
    _ASCII_LUT[ord(_ch)] = TOKEN_TO_ID[_ch]


def normalize_sequence(seq: str) -> str:
    """Uppercase, strip whitespace and stop symbols (*), map non-alphabet chars to X."""
    s = "".join(seq.split()).upper().replace("*", "")
    if not s:
        return ""
    if all(ch in VALID_RESIDUE_CHARS for ch in s):
        return s
    return "".join(ch if ch in VALID_RESIDUE_CHARS else "X" for ch in s)


def unknown_fraction(seq: str) -> float:
    """Fraction of unknown ('X') residues in a normalized sequence."""
    if not seq:
        return 1.0
    return seq.count("X") / len(seq)


def sha256_seq(seq: str) -> str:
    """SHA-256 hex digest of a normalized amino acid sequence."""
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def sha256_mtrim(seq: str) -> str:
    """SHA-256 hex digest after stripping a single N-terminal initiator methionine ('M')."""
    trimmed = seq[1:] if seq.startswith("M") and len(seq) > 1 else seq
    return hashlib.sha256(trimmed.encode("ascii")).hexdigest()


def encode_sequence(seq: str, add_special_tokens: bool = True) -> np.ndarray:
    """Encode a normalized sequence into uint8 token IDs (optionally wrapped with <cls>/<eos>)."""
    raw = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    raw_clamped = np.minimum(raw, 127)
    body = _ASCII_LUT[raw_clamped]
    if not add_special_tokens:
        return body.copy()
    out = np.empty(len(body) + 2, dtype=np.uint8)
    out[0] = CLS_ID
    out[1:-1] = body
    out[-1] = EOS_ID
    return out


def decode_tokens(tokens: Iterable[int]) -> str:
    """Decode token IDs back into a normalized amino-acid sequence string (stripping special tokens)."""
    chars: list[str] = []
    for tid in tokens:
        t = int(tid)
        if t in SPECIAL_IDS:
            continue
        chars.append(ID_TO_TOKEN[t])
    return "".join(chars)
