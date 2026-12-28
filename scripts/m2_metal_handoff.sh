#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd /Users/keyanazbijari-studio/Projects/scaling-study

echo "[handoff] Waiting for runs/m2_c0/esm2_S1_lr1e-3/exposure.json..."
while [ ! -f runs/m2_c0/esm2_S1_lr1e-3/exposure.json ]; do
  sleep 30
done

echo "[handoff] esm2_S1 completed! Stopping old m2-calibration before unfused bimamba1_S1..."
tmux kill-session -t m2-calibration 2>/dev/null || true
pkill -f run_m2.py 2>/dev/null || true
sleep 2
rm -rf runs/m2_c0/bimamba1_S1_lr1e-3

echo "[handoff] Running full unit tests + Metal 4 benchmark on idle M5 Ultra GPU..."
.venv/bin/pytest tests/test_packing_isolation.py tests/test_flops_parity.py | tee runs/metal_scan_bench.log
.venv/bin/python -u - << "PY" | tee -a runs/metal_scan_bench.log
import time, numpy as np, torch
from pathlib import Path
from scaling_study.data.dataloader import build_packed_batch
from scaling_study.models.flops import load_scale_configs
from scaling_study.models.bimamba1 import BiMamba1Model

dev = torch.device("mps")
for scale in ["S1", "S2", "S3"]:
    _, m_cfg = load_scale_configs(Path("configs/models.yaml"), scale)
    for pack_tok in [2048, 4096]:
        seqs = [np.random.default_rng(i).integers(4, 24, size=256, dtype=np.uint8) for i in range(pack_tok // 256)]
        batch = build_packed_batch(seqs, pack_max_tokens=pack_tok, rng=np.random.default_rng(0)).to(dev)
        model = BiMamba1Model(m_cfg).to(dev)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
            logits = model.forward_packed(batch)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), batch.labels.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                logits = model.forward_packed(batch)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), batch.labels.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        print(f"Fused Metal4 BiMamba1-{scale} pack={pack_tok}: {(5*pack_tok)/dt:8.0f} tok/s  mem={torch.mps.current_allocated_memory()/1e6:6.1f}MB", flush=True)
        del model
        torch.mps.empty_cache()
PY

echo "[handoff] Relaunching m2-calibration in tmux with fused Metal 4 kernel!"
tmux new-session -d -s m2-calibration "export PATH=\"/opt/homebrew/bin:/usr/local/bin:\$PATH\"; cd /Users/keyanazbijari-studio/Projects/scaling-study && caffeinate -is .venv/bin/python -u scripts/run_m2.py 2>&1 | tee -a runs/m2.log"
echo "[handoff] Done!"
