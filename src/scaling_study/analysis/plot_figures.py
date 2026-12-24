"""Publication-ready IsoFLOP U-curve and Pareto frontier plotting helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_isoflop_curves(
    records: list[dict],
    out_path: Path,
    title: str = "IsoFLOP Curves: BiMamba-1 vs. ESM-2",
) -> None:
    """Plot validation loss vs. non-embedding parameters grouped by (arch, budget_flops)."""
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    groups: dict[tuple[str, float], list[tuple[float, float]]] = {}
    for rec in records:
        key = (str(rec["arch"]), float(rec["budget_flops"]))
        groups.setdefault(key, []).append((float(rec["n_non_emb_params"]), float(rec["val_loss"])))

    for (arch, budget), pts in sorted(groups.items()):
        pts_sorted = sorted(pts, key=lambda p: p[0])
        xs = np.array([p[0] for p in pts_sorted])
        ys = np.array([p[1] for p in pts_sorted])
        style = "-o" if "mamba" in arch.lower() else "--s"
        ax.plot(xs, ys, style, label=f"{arch} ({budget:.1e} FLOPs)")

    ax.set_xscale("log")
    ax.set_xlabel("Non-embedding parameters $N$")
    ax.set_ylabel("Held-out MLM loss (nats)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
