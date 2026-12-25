# Scaling Study Specification: Bidirectional Mamba-1 vs. ESM-2 at Fixed Compute Budgets

> [!NOTE]
> **Status:** Draft Specification (Tailored for Mac Studio — Apple M5 Ultra)  
> **Target Repository:** [`a2-labs-research/scaling-study`](https://github.com/a2-labs-research/scaling-study) (cloned at `/Users/keyanazbijari-studio/Projects/scaling-study`)  
> **Primary Scope (Phase 1):** Masked Language Modeling (MLM) loss & IsoFLOP scaling laws on **UniRef50** & **OMG (`OMG_prot50`)**, with full training-partition provenance tracking so any future downstream eval sets can be filtered cleanly.  
> **Core Comparison:** Bidirectional Mamba-1 vs. ESM-2 (Pre-LN RoPE Transformer) under matched training FLOP budgets on Apple M5 Ultra (Metal 4)

---

## 1. Objective & Research Questions

This study measures the **compute-optimal scaling behavior** of **Bidirectional Mamba-1** (selective state-space model) versus **ESM-2** (Pre-LN RoPE Transformer) on masked language modeling (MLM) of protein sequences under **strictly matched compute budgets**.

### Primary Research Questions (Phase 1 — MLM Scaling)
1. **IsoFLOP Pareto Frontier:** At fixed training FLOPs $C$, which architecture achieves lower held-out MLM cross-entropy loss $L^*(C)$, and how do their scaling exponents $(\alpha, a, b)$ differ in $L^*(C) = L_\infty + A C^{-\alpha}$, $N^*(C) \propto C^a$, and $D^*(C) \propto C^b$?
2. **Corpus & Sequence-Entropy Interaction (UniRef50 vs. OMG):** Does architectural advantage shift between curated reference clusters (**UniRef50**) and higher-diversity metagenomic proteins (**OMG_prot50**), including cross-domain evaluation (train on UniRef50 $\to$ evaluate on OMG_prot50, and vice versa)?

*(Downstream biological evaluations — e.g., TAPE, DGEB, Pfam, contact prediction — are deferred to a follow-up phase; Phase 1 records immutable training-partition sequence ledgers so any downstream eval set can be strictly filtered against the exact sequences seen by each checkpoint.)*

---

## 2. Experimental Pipeline Overview

```mermaid
flowchart LR
    subgraph Data["1. Raw Corpora"]
        U["UniRef50<br/>FASTA"]
        O["OMG_prot50<br/>Parquet Shards"]
    end

    subgraph Prep["2. Clean, Split & Partition"]
        F["Length Filter (32-1022 aa)<br/>Canonical AA Sanitization<br/>Exact SHA-256 Dedup"]
        D["Val-Split Decontam<br/>4-Layer Firewall vs.<br/>val_uniref50 & val_omg50"]
        M["Immutable Partition Shards<br/>uint8 Memmap + Sequence Ledger<br/>(part_000..part_K)"]
    end

    subgraph Sweep["3. Fixed-Compute IsoFLOP Grid"]
        E2["ESM-2 Family<br/>(Matched Non-Emb N)"]
        BM["BiMamba-1 Family<br/>(Matched Non-Emb N)"]
        C["Compute Ladder<br/>Fixed FLOP Budgets C_k"]
    end

    subgraph Analysis["4. MLM Eval, Fits & Ledger"]
        V["In-Domain & Cross-Domain<br/>MLM Loss + Length Buckets"]
        S["IsoFLOP Parabolas &<br/>Chinchilla Surface Fits"]
        L["Per-Run Exposure Ledger<br/>(Enables Future Eval Filtering)"]
    end

    U --> F
    O --> F
    F --> D
    D --> M
    M --> C
    C --> E2
    C --> BM
    E2 --> V
    BM --> V
    E2 --> L
    BM --> L
    V --> S
```

---

## 3. Target Hardware (Mac Studio — Apple M5 Ultra) & Execution Contract

This study is configured to run natively on the local **Mac Studio (`Mac17,15`)**:

| Component | Specification |
| :--- | :--- |
| **Host** | Mac Studio (`Mac17,15`, `KeyansMacStudio.lan`) |
| **SoC** | **Apple M5 Ultra** |
| **CPU** | **30 cores** (10 Super + 20 Performance) |
| **GPU** | **64-core Apple M5 Ultra GPU** (Metal 4) |
| **Unified Memory** | **256 GB** unified memory (shared CPU/GPU address space) |
| **Storage** | 926 GiB internal NVMe SSD (**676 GiB free**; `/Users/keyanazbijari-studio/data/omg/` pre-staged) |
| **OS & Toolchain** | macOS 27.2.1 (Build 26B131), `uv 0.13.8`, Python `3.12.16` (`aarch64-apple-darwin`), Homebrew |

### Execution Contract on Apple M5 Ultra
- **Single-Host Execution Invariance:** Global batch size in tokens ($B_{\text{tok}}$), sequence order, masking RNG stream, and precision rules are fixed per experiment config. All runs execute on the single 64-core M5 Ultra GPU using microbatching + gradient accumulation (no `DDP`/`FSDP` overhead).
- **Apple Silicon / Metal 4 Backend (No CUDA Dependencies):** CUDA-only packages (`flash-attn`, `mamba-ssm`, `causal-conv1d`) are not available on macOS. Training uses **Metal 4** via **PyTorch MPS** or **MLX** (with custom Metal kernels / parallel scan for BiMamba-1 and block-diagonal SDPA for ESM-2; see Section 5).
- **Unified Memory Exploitation (256 GB):**
  - Zero host-to-device staging copies (`pin_memory: false`).
  - Large microbatches and full-scale models (`S1–S6`, and up to `S8` 300M) fit comfortably in unified memory **without activation checkpointing** for `S1–S6` (optional only at `S7–S8` or Phase 2 long contexts $L \ge 4096$).
  - Memory-mapped `uint8` token arrays + `uint64` offset indices (~1 byte/token) stay hot in the macOS page cache with negligible I/O overhead.
- **CPU Parallelism (30 Cores):** Data preprocessing, SHA-256 deduplication, Parquet partition building, and MMseqs2 decontamination run across up to 24–30 CPU threads (`--threads 24` to leave headroom for system responsiveness; `mmseqs2` installed via Homebrew/ARM64 binary).
- **Precision Contract:** BF16 mixed precision on Metal 4 for forward/backward matmuls and scans, with FP32 master weights, FP32 normalization layers, and FP32 SSM parameters (`A_log`, `D`, `dt_proj.bias`) for numerical stability.
- **Storage & Checkpoint Policy (676 GiB Free Budget):** Retain full optimizer state only for the active/resumable run; archive completed runs as weights-only BF16 checkpoints plus full JSONL telemetry so the entire Phase 1 sweep + datasets + partitions stay well within the 676 GiB free envelope.
- **Dual Compute Reporting:**
  1. **Primary axis (hardware-independent):** Exact model training FLOPs $C$ (excluding any activation-checkpointing recomputation).
  2. **Secondary axis (hardware-dependent, paired):** Wall-clock **M5 Ultra GPU-hours**, strictly compared across paired runs executed under identical macOS (`27.2.1`), Metal 4, and PyTorch/MLX versions (logged alongside achieved throughput in tokens/sec and unified memory usage).

---

## 4. Datasets, Partition Provenance & Decontamination

### 4.1 Data Sources (Mac Studio Local `$DATA_ROOT = /Users/keyanazbijari-studio/data`)
- **Pre-Staged OMG Database (Already on Disk):**
  - `/Users/keyanazbijari-studio/data/omg/pool.sqlite` (**109 GB**, MGnify + IMG `parents`/`records`/`segments` SQLite store)
  - `/Users/keyanazbijari-studio/data/omg/pools/` (**2.7 GB**, frozen OMG parquet shards `records_0..6.parquet` + `receipt.json`)
- **OMG_prot50 (Parquet Shards):** `$DATA_ROOT/omg/prot50/train-*.parquet` (`tattabio/OMG_prot50`, Parquet columns `['id', 'sequence']`, or exported directly from the local OMG store).
- **UniRef50:** `$DATA_ROOT/uniref50/uniref50.fasta.gz` (FASTA).
- **OMG Contigs (Optional Phase 2 — Long-Context):** `$DATA_ROOT/omg/contigs/train-*.parquet` (`tattabio/OMG`, multi-gene genomic contigs).
- **Deferred Downstream Eval Suites (Phase 3+):** `$DATA_ROOT/evals/{tape,dgeb}`, `$DATA_ROOT/pfam`, or any future benchmark added later.

### 4.2 Preprocessing, Validation Splits & MLM Decontamination
1. **Sequence Cleaning (Phase 1 — Single Proteins):**
   - Uppercase all residues; strip whitespace and terminal stop symbols (`*`); retain sequences with $32 \le L \le 1022$ residues (max tokenized length $1024$ including `<cls>` and `<eos>`).
   - Map residues consistently to the standard 33-token **ESM-2 vocabulary** (`<cls>`, `<pad>`, `<eos>`, `<unk>`, 20 standard AAs, `B, U, Z, O, X, ., -`, `<mask>`). Reject sequences with $>5\%$ unknown (`X`) residues.
   - Exact deduplication within each corpus via SHA-256 of the normalized sequence string.
2. **Held-Out MLM Validation & Extrapolation Splits:**
   - Sample stratified validation sets of **10,000 sequences** each from UniRef50 (`val_uniref50`) and OMG_prot50 (`val_omg50`), stratified across length buckets: `[32–128)`, `[128–256)`, `[256–512)`, `[512–1022]`.
   - Build a held-out **length-extrapolation split** (`1024 < L <= 2048`, 2,000 sequences per corpus).
   - Combine all four held-out splits into `mlm_val_blocklist.fasta` (frozen with SHA-256).
3. **Phase 1 Decontamination Firewall (Train vs. Held-Out MLM Validation Only):**
   - Exclude from both the UniRef50 and OMG_prot50 training pools any candidate sequence matching `mlm_val_blocklist.fasta` under any of four layers:
     - **L1 (Exact & M-Trim Hash):** Exact SHA-256 match on the normalized sequence or initiator-`M`-stripped variant.
     - **L2 (Substring / Domain Containment):** Exact substring match ($\ge 20\text{ aa}$) in either direction (`val in train` or `train in val`).
     - **L3 (MMseqs2 Homology):** High-sensitivity `mmseqs search` (`-s 7.5 -e 1e-3 --max-seqs 10000 --alignment-mode 3`) at `fident >= 0.30` and coverage $\ge 80\%$ across all three coverage modes (`--cov-mode 0` global, `1` val-in-train, `2` train-in-val).
     - **L4 (High-Identity Local Span):** Any local alignment with `fident >= 0.80` and alignment length $\ge 30\text{ aa}$.
   - **Independent Post-Build Audit (`verify_val_decontam.py`):** Decode the finalized binary training partitions back to amino-acid sequences and assert strictly **0 hits** across L1–L4 against `mlm_val_blocklist.fasta` in both directions.

### 4.3 Immutable Training Partitions & Sequence Exposure Tracking (For Future Downstream Eval Filtering)
Rather than preemptively deleting protein families for downstream benchmarks we are not yet running, **every training partition and every model's exact training exposure are tracked deterministically** so any future downstream eval suite can be filtered cleanly with zero guesswork:

1. **Immutable Numbered Partitions (`partitions/<corpus>/part_000 .. part_K`):**
   - Shuffle each decontaminated training pool with a fixed deterministic seed and slice it into immutable, content-addressed partitions of fixed token budget (e.g., **100M tokens per partition**).
   - Each partition directory contains:
     - `tokens.bin` (`uint8` flat token array) and `offsets.bin` (`uint64` sequence boundaries)
     - `index.parquet` — compact per-sequence ledger with columns: `partition_id`, `local_idx`, `source_id`, `seq_sha256`, `seq_sha256_mtrim`, `length_aa`, `source_shard`
     - `manifest.json` — SHA-256 checksums of `tokens.bin`, `offsets.bin`, `index.parquet`, corpus revision, filter config, and `mlm_val_blocklist.sha256`.
   - **Single-Epoch Guarantee:** Provision enough partitions to exceed the study's maximum token budget $D_{\max}$ so no sequence is repeated.
2. **Per-Run Exact Exposure Ledger (`runs/<run_id>/exposure.json`):**
   - Every training run consumes partitions strictly in deterministic order (`part_000`, `part_001`, ...) and logs at completion (and every checkpoint save):
     - `corpus`, `corpus_manifest_sha256`
     - `partitions_full`: list of fully consumed partition IDs (e.g. `["part_000", "part_001"]`)
     - `partition_partial`: `{"partition_id": "part_002", "start_idx": 0, "end_idx_exclusive": 184320}`
     - `total_sequences_seen`, `total_tokens_seen`, and a rollup `exposure_sha256`.
   - Because paired `(ESM-2, BiMamba-1)` runs at each `(C, N)` consume the same ordered partition stream, their exact seen-sequence sets are cleanly comparable and auditable.
3. **Future Downstream Eval Filtering Workflow (Post-Hoc & Pre-Hoc Ready):**
   - Whenever any downstream benchmark (TAPE, DGEB, Pfam, contacts, ProteinGym, etc.) is evaluated on trained checkpoints later, `export_exposure_fasta.py` reconstructs the **exact FASTA (or MMseqs2 DB)** of all sequences seen by a checkpoint (or union of partitions across the study) in seconds directly from the immutable partition shards.
   - Running the 4-layer firewall (**L1–L4**) between the benchmark and the checkpoint's exact seen partitions produces:
     - An **overlap & contamination audit** (`overlap_report.tsv`) per benchmark and identity band (exact, substring, $\ge 90\%$, $\ge 50\%$, $\ge 30\%$), and
     - A **filtered zero-leakage eval split** removing any eval sequence (or pair/operon partner) that matches a seen training partition — allowing strictly clean downstream evaluation without retraining, *or* exact partition exclusion if a clean retrain is ever desired.

---

## 5. Model Architectures & Parity Rules

Both architectures share identical:
- **Tokenizer & Embeddings:** 33-token ESM-2 alphabet, learned token embeddings of dimension $d_{\text{model}}$, no learned absolute positional embeddings (ESM-2 uses RoPE; BiMamba-1 relies on forward/reverse recurrence + depthwise conv).
- **MLM Head:** Norm $\to$ Linear($d_{\text{model}} \to d_{\text{model}}$) $\to$ GELU $\to$ Norm $\to$ Linear($d_{\text{model}} \to 33$), weight-tied to input token embeddings.
- **Objective:** Dynamic BERT/ESM-2 masking — sample 15% of non-special residues per sequence (80% `<mask>`, 10% uniform random standard AA, 10% unchanged); cross-entropy loss computed strictly over masked positions.
- **Parameter Matching:** Models at each scale tier are matched on **non-embedding parameters** $N$ within $\pm 3\%$.

### 5.1 ESM-2 Architecture (Transformer Baseline)
- Pre-LayerNorm residual blocks: `x = x + Attention(LN(x))` followed by `x = x + FFN(LN(x))`.
- Multi-Head Self-Attention with **RoPE** on Q/K (with per-sequence position IDs resetting to `0 .. L_i - 1` at every packed sequence boundary), head dimension $d_{\text{head}} = 64$ (or 32 at micro-scale), computed over the **packed sequence batch** using Metal 4 block-diagonal SDPA (`torch.nn.functional.scaled_dot_product_attention` on MPS or `mx.fast.scaled_dot_product_attention` on MLX) keyed by `cu_seqlens` so attention never crosses sequence boundaries.
- Feed-Forward Network: standard ESM-2 GELU MLP ($d_{\text{ff}} = 4 d_{\text{model}}$) or SwiGLU ($d_{\text{ff}} = \lfloor \frac{8}{3} d_{\text{model}} \rfloor_{64}$; see Section 12).

### 5.2 Bidirectional Mamba-1 Architecture
To ensure clean bidirectionality without hidden parameter inflation or cross-sequence leakage:
- **Canonical BiMamba-1 Block (Parallel Split-Branch + Residual):**
  - Pre-RMSNorm $\to$ parallel forward `Mamba(x)` and reverse `unflip(Mamba(flip(x)))` branches $\to$ scaled sum ($1/\sqrt{2}$ or learned residual gate) + residual connection.
  - Mamba-1 hyperparameters: `d_state = 16`, `d_conv = 4`, `expand = 2` (pure BiMamba stack; layer count $L_{\text{layers}}$ tuned at each $d_{\text{model}}$ to match ESM-2 non-embedding $N$).
  - **Optional Controlled Variants:**
    - *BiMamba-1 + FFN Hybrid:* parallel fwd/rev with `expand = 1` + identical MLP to ESM-2 to isolate the sequence mixer (SSM vs. Self-Attention) while holding the channel mixer fixed.
    - *BiMamba-S (Shared Projections, LC-PLM style):* shared input/output linear projections across forward and reverse scans as an ablation baseline.
- **Packed Sequence Flipping & Boundary-Reset Procedure (Mandatory):**
  - Variable-length sequences are concatenated end-to-end into a flat packed 1D stream of length $T = \sum_{i=1}^{K} L_i$ accompanied by `cu_seqlens` (shape `(K + 1,)`) and `seq_idx` (shape `(1, T)`, integer ID per sequence; any optional trailing fill to fixed pack capacity $T_{\text{pack}}$ is marked with a sentinel mask and never attends or contributes loss).
  - **Reverse-Branch Flipping:** Construct a precomputed within-sequence segment-reversal involution `rev_idx` (reversing each valid slice `[cu_seqlens[i] : cu_seqlens[i+1]]` in place, so `rev_idx[rev_idx] == arange(T)`). The reverse branch gathers `x_rev = x[:, rev_idx]`, runs the SSM + depthwise conv over `x_rev` with the **same** `seq_idx` and `cu_seqlens`, and scatters back via `y_rev[:, rev_idx]`. Trailing pack padding (if any) stays at the tail and never leaks into the start of a reverse scan.
  - **Strict Cross-Sequence Isolation & Metal 4 Kernel Strategy:** Both the depthwise `causal_conv1d` (`d_conv = 4`) and the selective SSM recurrence ($h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$) **must reset state to zero at every `seq_idx` boundary** in both forward and reverse passes (zero-gated transition $\bar{A}_t \leftarrow 0$ and zeroed conv taps at segment starts). Because CUDA `mamba-ssm`/`causal-conv1d` are unavailable on macOS, the Mac Studio uses a **Metal 4 fused kernel** (via MLX custom Metal kernel or PyTorch MPS C++/Metal extension / associative parallel scan) for production throughput, validated against the pure-PyTorch reference fallback (`use_ref_kernels=True`).
  - **Mandatory Verification Gate:** Enforced by an automated unit test verifying that running packed multi-sequence batches `[seq_A, seq_B, ...]` yields identical forward outputs and backward gradients ($< 10^{-5}$ max abs diff in FP32) to running each sequence independently, with exact zero cross-sequence gradient flow ($\partial y_B / \partial x_A = 0$).
- **Precision & Regularization Hygiene:** Keep `A_log`, `D`, and `dt_proj.bias` in FP32 with `weight_decay = 0.0`.

### 5.3 Extensible Model Scale Ladder
A smooth geometric parameter ladder covering micro-to-large protein language model scales (subset selected according to the active compute range):

| Scale Tag | Target $N$ (Non-Emb) | $d_{\text{model}}$ | ESM-2 ($L_{\text{layers}}$, $n_{\text{heads}}$) | BiMamba-1 ($L_{\text{layers}}$, `expand=2`, `d_state=16`) |
| :--- | :---: | :---: | :---: | :---: |
| **`S1`** | ~1.2M | 128 | 6 layers, 4 heads ($d_h=32$) | 5 layers |
| **`S2`** | ~3.6M | 192 | 8 layers, 3 heads ($d_h=64$) | 7 layers |
| **`S3`** | ~8.0M | 256 | 10 layers, 4 heads ($d_h=64$) | 9 layers |
| **`S4`** | ~18M | 384 | 10 layers, 6 heads ($d_h=64$) | 9 layers |
| **`S5`** | ~35M | 512 | 11 layers, 8 heads ($d_h=64$) | 10 layers |
| **`S6`** | ~70M | 640 | 14 layers, 10 heads ($d_h=64$) | 13 layers |
| **`S7`** | ~150M | 768 | 21 layers, 12 heads ($d_h=64$) | 20 layers |
| **`S8`** | ~300M | 1024 | 24 layers, 16 heads ($d_h=64$) | 22 layers |

*(Exact layer counts are verified programmatically by `src/scaling_study/models/flops.py` to enforce $|N_{\text{BiMamba}} - N_{\text{ESM2}}| / N_{\text{ESM2}} \le 3\%$.)*

---

## 6. Compute Accounting & IsoFLOP Budget Grid

### 6.1 Exact FLOPs Definition (Primary Compute Axis)
The coarse $C \approx 6ND$ approximation is **not** used as the budget controller, because ESM-2 includes quadratic attention compute ($O(L^2 d)$) while BiMamba-1 includes directional selective-scan compute ($O(L d_{\text{inner}} d_{\text{state}})$).

Total training FLOPs is computed via an **exact analytic counter** verified against `torch.utils.flop_counter.FlopCounterMode` (tolerance $< 2\%$):

- **ESM-2 per sequence of length $L$ (forward + backward, $3\times$ forward):**
  $$C_{\text{ESM2}}(L) = 6 N_{\text{non-emb}} \cdot L + 12 \, L_{\text{layers}} \, d_{\text{model}} \, L^2$$
  *(Plus LM-head projection $6 \, d_{\text{model}} |V| L$; negligible for $|V| = 33$.)*
- **BiMamba-1 per sequence of length $L$ (forward + backward, $3\times$ forward):**
  $$C_{\text{BiMamba}}(L) = 6 N_{\text{linear}} \cdot L + 3 \cdot C_{\text{conv1d}}(L) + 3 \cdot C_{\text{selective\_scan}}(L)$$
  counting all MACs as 2 FLOPs across both forward and reverse branches.
- **Dynamic Length-Weighted Accounting:** Accumulate exact per-step FLOPs $\sum_t C_{\text{step}}(t)$ over the actual unpadded sequence lengths in every batch, and terminate training cleanly at $C_{\text{target}}$.

### 6.2 Modular Compute Budget Ladder
Budgets are spaced in half-decade ($\sim 3\times$) increments so any contiguous 4-to-5 tier window spans ~2 orders of magnitude in compute and cleanly resolves IsoFLOP valleys $N^*(C)$:

| Budget Tier | Fixed Compute $C$ (FLOPs) | Candidate Model Scales | Role |
| :--- | :---: | :--- | :--- |
| **`C0`** | $1 \times 10^{15}$ | `S1 – S3` | Pipeline smoke test & FLOP calibration |
| **`C1`** | $3 \times 10^{15}$ | `S1 – S4` | Low-compute IsoFLOP anchor & LR sweep |
| **`C2`** | $1 \times 10^{16}$ | `S1 – S5` | IsoFLOP tier |
| **`C3`** | $3 \times 10^{16}$ | `S2 – S6` | IsoFLOP tier |
| **`C4`** | $1 \times 10^{17}$ | `S3 – S6` | IsoFLOP tier |
| **`C5`** | $3 \times 10^{17}$ | `S4 – S7` | Extended frontier tier |
| **`C6`** | $1 \times 10^{18}$ | `S5 – S8` | Large-scale frontier tier |

At each active tier $C_k$, sweep **5 model scales** bracketing the minimum validation loss $N^*(C_k)$ (ensuring at least one clearly under-parameterized and one clearly over-parameterized point on each side of the U-curve).

---

## 7. Training & Hyperparameter Protocol

1. **Per-Architecture LR Calibration:** Before launching the main IsoFLOP grid, run a 5-point LR sweep ($\{3\times 10^{-4}, 6\times 10^{-4}, 1\times 10^{-3}, 2\times 10^{-3}, 3\times 10^{-3}\}$) independently for **ESM-2** and **BiMamba-1** at two reference scales (e.g., `S2` and `S4` under `C1`) to fit an architecture-specific peak LR rule $\eta(N)$ — ensuring neither architecture is handicapped by a mismatched learning rate.
2. **Optimizer:** `AdamW` ($\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$, `weight_decay = 0.01`, gradient norm clip `1.0`). Zero weight decay on embeddings, biases, norm gains, and Mamba `A_log`/`D`.
3. **Schedule:** Linear warmup over 5% of $C_{\text{target}}$, followed by cosine decay to $0.1 \times \eta_{\max}$ at exactly $C_{\text{target}}$. Each $(C, N)$ point runs an independent cosine trajectory (gold-standard Hoffmann/Chinchilla protocol; WSD cooldowns are optional only if empirically verified against cosine at `C2`).
4. **Sequence Packing & Batching:**
   - Fixed global token batch size $B_{\text{tok}}$ (default `65,536` tokens/step for `C0–C4`, optionally scaled smoothly at `C5–C6` per critical batch size).
   - Sequences are packed greedily / best-fit into contiguous fixed-capacity token packs emitting `(input_ids, labels, cu_seqlens, seq_idx, pos_ids, rev_idx)`, driving padding waste to $< 1\%$ for both ESM-2 and BiMamba-1.
   - Paired `(ESM-2, BiMamba-1)` runs at each `(C, N)` receive the exact same packed sequence stream and masking seeds.
5. **Reproducibility & Variance:**
   - Seed `0` across the full grid; replicate with seeds `{1, 2}` at the estimated IsoFLOP optimum $N^*(C)$ for each main budget tier to quantify run-to-run variance.
6. **Telemetry & Exposure Logging:**
   - **Step Telemetry (JSONL Every 50 Steps):** `step`, `tokens_seen`, `masked_tokens_seen`, `flops_cumulative`, `wall_clock_sec`, `train_loss`, `grad_norm`, `lr`, `peak_metal_mem_mb`, `peak_rss_mb`, `tokens_per_sec`, `mfu_est`, `padding_fraction`, `current_partition_id`, `partition_seq_cursor`, plus Mac Studio hardware/macOS/Metal metadata header.
   - **Exposure Manifest (`exposure.json`):** Written at every checkpoint and run completion, recording the exact consumed partition IDs and ending sequence index so the model's exact training set can always be reconstructed.
   - **Validation Schedule:** Periodic validation every 10% of $C_{\text{target}}$ on a fixed 2,000-sequence subset; full 10,000-sequence validation + length-bucket breakdown at $C_{\text{target}}$.

---

## 8. MLM Evaluation & Scaling Law Analysis

### 8.1 Phase 1 Evaluation (MLM Loss & Perplexity)
- **Primary Metric:** Held-out MLM cross-entropy loss (nats/masked residue) and perplexity ($\exp(L)$) with fixed evaluation masks across:
  - `val_uniref50` (10k sequences)
  - `val_omg50` (10k sequences)
  - Length-stratified buckets (`32–128`, `128–256`, `256–512`, `512–1022`) and OOD length extrapolation (`1024–2048`).
- **2×2 Cross-Domain Matrix:** Compare in-domain vs. cross-domain transfer across `(Train: UniRef50, OMG_prot50) × (Eval: UniRef50, OMG_prot50)`.

### 8.2 Scaling Law Fitting
1. **IsoFLOP Parabolas:** For each budget $C_k$, fit a quadratic in $\log N$:
   $$\log L(N; C_k) = \gamma_k (\log N - \log N^*(C_k))^2 + \log L^*(C_k)$$
   Extract $N^*(C_k)$, $D^*(C_k)$, and $L^*(C_k)$ with bootstrap 95% confidence intervals.
2. **Power-Law Frontiers:** Fit $L^*(C) = L_\infty + A C^{-\alpha}$, $N^*(C) \propto C^a$, and $D^*(C) \propto C^b$ (checking $a + b \approx 1$).
3. **Joint Parametric Surface (Cross-Check):** Fit $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ via Huber loss + multi-start L-BFGS across all runs.
4. **Effective Compute Multiplier:** Report $C_{\text{ESM2}}(L) / C_{\text{BiMamba}}(L)$ across the loss range on both the **FLOP** axis and (when paired on identical hardware) the **wall-clock** axis.

### 8.3 Deferred Downstream Evaluation & Post-Hoc Eval Filtering (Future Phase)
Once MLM scaling frontiers are established, downstream biological benchmarks (TAPE, DGEB, Pfam, long-range contacts, or new evals) can be added cleanly without altering Phase 1 training:
- Use each checkpoint's `exposure.json` + `export_exposure_fasta.py` to materialize the exact sequences seen during pretraining.
- Run the 4-layer firewall (**L1–L4**, Section 4.2) against any candidate downstream benchmark (splitting pair/operonic tasks into individual proteins) to filter out contaminated eval sequences and report clean zero-leakage downstream scores alongside overlap statistics.

---

## 9. Optional Phase 2: Long-Context Contig Scaling

After Phase 1 (single proteins, $L \le 1024$), extend the MLM scaling study into the quadratic-attention crossover regime using multi-gene genomic contigs (`OMG` contigs):
- **Contig Partition Tracking & Val Decontamination:** Extract every constituent protein ORF from each contig, decontaminate against Phase 2 held-out validation contigs (and `mlm_val_blocklist.fasta`) via L1–L4, and store an ORF-level partition ledger (`contig_id -> [orf_sha256, ...]`) so future downstream eval sets can be filtered against all constituent ORFs in every seen contig.
- Train parameter-matched models (e.g., `S4`–`S6`) at context lengths $L \in \{1024, 2048, 4096, 8192\}$ under fixed FLOPs and fixed wall-clock budgets.
- Measure masked loss (both intra-gene and cross-gene operon context), throughput (tokens/sec), peak memory, and the empirical crossover length $L_{\text{cross}}$ where BiMamba-1 overtakes ESM-2.

---

## 10. Proposed Repository Layout (`a2-labs-research/scaling-study`)

```text
scaling-study/
├── README.md
├── SPEC.md                        # Copy of this specification
├── pyproject.toml                 # Editable install & dependencies
├── configs/
│   ├── models.yaml                # S1..S8 matched ESM-2 & BiMamba-1 configs
│   ├── budgets.yaml               # C0..C6 FLOP budgets & training hyperparams
│   ├── data.yaml                  # Configurable $DATA_ROOT paths, partition size & filters
│   └── hardware/
│       └── mac_studio_m5_ultra.yaml # M5 Ultra runtime profile (mps/mlx, pin_memory: false, microbatch, grad_accum)
├── src/scaling_study/
│   ├── data/
│   │   ├── tokenizer.py           # 33-token ESM-2 alphabet
│   │   ├── decontaminate.py       # 4-layer firewall (exact, substring, MMseqs2 cov-mode 0/1/2 + L4)
│   │   ├── build_partitions.py    # Stream UniRef50/OMG -> immutable part_000..K (uint8 memmap + index.parquet)
│   │   ├── verify_val_decontam.py # Independent post-build audit against mlm_val_blocklist.fasta
│   │   ├── export_exposure.py     # Reconstruct exact seen-sequence FASTA/MMseqs DB from any run's exposure.json
│   │   └── dataloader.py          # Deterministic partition-tracked, sequence-packed MLM batcher
│   ├── models/
│   │   ├── esm2.py                # Pre-LN RoPE Transformer (packed varlen SDPA/FlashAttn)
│   │   ├── bimamba1.py            # Bidirectional Mamba-1 (packed segment-flip + boundary resets)
│   │   └── flops.py               # Analytic FLOP counter + FlopCounterMode verifier
│   ├── train/
│   │   ├── trainer.py             # Fixed-FLOP training loop, BF16, checkpointing + exposure.json writer
│   │   └── optim.py               # Param groups (zero WD on norms/A_log/D), cosine LR
│   ├── eval/
│   │   ├── mlm_eval.py            # Held-out MLM loss/perplexity + length buckets + 2x2 cross-domain matrix
│   │   └── filter_eval_set.py     # Future helper: filter any downstream eval set against a run's seen partitions
│   └── analysis/
│       ├── fit_scaling.py         # IsoFLOP parabolas & Chinchilla surface fits
│       └── plot_figures.py        # Publication-ready SVG/PNG plots
├── tests/
│   ├── test_packing_isolation.py  # Exact packed vs unpacked parity & zero cross-seq grad leakage (BiMamba + ESM-2)
│   ├── test_flops_parity.py       # Analytic FLOPs vs PyTorch FlopCounterMode (<2%)
│   ├── test_param_matching.py     # ESM-2 vs BiMamba-1 non-emb params (<3%)
│   └── test_partition_ledger.py   # Verify 0 val leakage + exact round-trip reconstruction from exposure.json
└── runs/                          # Gitignored; weights-only checkpoints + JSONL logs + exposure.json
```

---

## 11. Phased Milestones & Acceptance Gates

| Milestone | Scope | Exit / Acceptance Criterion |
| :--- | :--- | :--- |
| **M0: Repo & Unit Tests** | Scaffold repo, implement `esm2.py`, `bimamba1.py`, `flops.py`, and unit tests. | Packed vs. independent single-sequence parity $< 10^{-5}$ (outputs & grads) with exact zero cross-sequence bleed for both BiMamba-1 and ESM-2; analytic FLOPs within $2\%$ of `FlopCounterMode`; non-emb params matched within $3\%$. |
| **M1: Partitioned Shards & Val Audit** | Build `mlm_val_blocklist.fasta`, run 4-layer val decontamination, emit immutable `part_000..K` shards with `index.parquet` ledgers, and run post-build verification. | Independent `verify_val_decontam.py` asserts strictly `0` L1–L4 hits between all training partitions and `mlm_val_blocklist.fasta`; partition manifests signed and `export_exposure.py` round-trip test passes. |
| **M2: Calibration (`C0`/`C1`)** | Per-architecture LR sweep + MLM loss sanity check + throughput profiling. | Smooth MLM loss convergence for both architectures, zero NaNs/divergences, verified FLOP termination and accurate `exposure.json` logging. |
| **M3: Primary IsoFLOP Grid** | Full sweep across chosen `C_min..C_max` tiers + 3-seed replication at $N^*(C)$. | Clean U-shaped IsoFLOP curves bracketing $N^*(C)$ at every tier; full JSONL telemetry and per-run `exposure.json` ledgers saved. |
| **M4: MLM Analysis & Scaling Fits** | 2×2 cross-domain MLM eval, length-bucket & OOD length extrapolation eval, IsoFLOP & Chinchilla fits. | Final report + figures comparing FLOP-matched (and paired wall-clock) MLM Pareto frontiers with 95% CIs. |
| **M5: Long-Context & Downstream (Optional)** | Phase 2 OMG contigs sweep ($L \in \{1024..8192\}$) and/or Phase 3 downstream evals filtered via `filter_eval_set.py` against each run's `exposure.json`. | Measured crossover length $L_{\text{cross}}$ and/or zero-leakage filtered downstream benchmark scores. |

---

## 12. Open Design Decisions

1. **BiMamba-1 Block Style:** **Pure BiMamba-1** (parallel fwd+rev `Mamba` with `expand=2`, no MLP) vs. **BiMamba-1 + FFN Hybrid** (parallel fwd+rev `Mamba` with `expand=1` + identical MLP to ESM-2 to isolate sequence mixing)?
2. **ESM-2 FFN Type:** Canonical ESM-2 **GELU MLP** ($4d$) or **SwiGLU** ($\frac{8}{3}d$)?
3. **Target Compute Range:** Which contiguous slice of the `C1–C6` ladder ($3\times 10^{15}$ to $10^{18}$ FLOPs) should be the primary Phase 1 target?
4. **Corpus Scope:** Run the full IsoFLOP grid symmetrically on **both** UniRef50 and OMG_prot50, or anchor the full grid on one corpus and run selected frontier tiers on the second?
5. **Partition Granularity:** Is **100M tokens per immutable partition** a good default size for tracking training exposure?
6. **Apple Silicon Execution Backend:** Run training on **PyTorch MPS** (keeping the existing PyTorch scaffold + adding a Metal/parallel-scan BiMamba-1 kernel) or port the training loop & models to **MLX** (native Metal 4 kernels and unified-memory execution on the 64-core M5 Ultra GPU)?
