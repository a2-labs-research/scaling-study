# scaling-study

A2 Labs fixed-compute IsoFLOP scaling study comparing **Bidirectional Mamba-1** against **ESM-2** (Pre-LN RoPE Transformer) on protein masked language modeling (MLM) across **UniRef50** and **OMG (`OMG_prot50`)**.

See [SPEC.md](SPEC.md) for the complete hardware-agnostic experimental specification, compute accounting protocol, sequence-packing architecture contract, and immutable partition ledger design.

## Quickstart

```bash
pip install -e ".[dev]" --no-deps --no-build-isolation
pytest -v
```

## M0 Verification Gates
- `tests/test_packing_isolation.py` — Packed vs. independent single-sequence forward/backward parity ($< 10^{-5}$) and exact zero cross-sequence gradient flow ($\partial y_B / \partial x_A = 0$) in both forward and reverse directions for ESM-2 and BiMamba-1 (`pure`, `hybrid`, `shared`).
- `tests/test_flops_parity.py` — Analytic non-$6ND$ FLOP formulas verified against PyTorch `FlopCounterMode` ($< 2\%$).
- `tests/test_param_matching.py` — Matched non-embedding parameter counts across scales `S1–S8` ($\le 3\%$).
- `tests/test_partition_ledger.py` — 4-layer validation decontamination firewall, immutable numbered partitions, independent post-build shard audit, fixed-FLOP smoke training, `exposure.json` round-trip reconstruction, and deferred downstream eval-set filtering.
