"""IsoFLOP quadratic parabola fits, frontier power laws, and joint Chinchilla surface fits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class IsoFLOPFit:
    budget_flops: float
    n_opt: float
    loss_opt: float
    curvature: float
    n_opt_ci95: tuple[float, float]
    loss_opt_ci95: tuple[float, float]


def fit_isoflop_parabola(
    params: np.ndarray,
    losses: np.ndarray,
    budget_flops: float,
    n_bootstrap: int = 500,
    seed: int = 0,
) -> IsoFLOPFit:
    """Fit log L(N; C) = a * (log N)^2 + b * log N + c and extract (N*(C), L*(C)) with bootstrap 95% CIs."""
    x = np.log(np.asarray(params, dtype=np.float64))
    y = np.log(np.asarray(losses, dtype=np.float64))
    if len(x) < 3:
        raise ValueError("Need at least 3 model sizes to fit an IsoFLOP parabola")

    a, b, c = np.polyfit(x, y, deg=2)
    if a <= 0:
        raise ValueError(f"IsoFLOP parabola is concave (a={a:.4e}); sweep may not bracket optimum")
    log_n_opt = -b / (2.0 * a)
    log_l_opt = c - (b * b) / (4.0 * a)

    rng = np.random.default_rng(seed)
    boot_n: list[float] = []
    boot_l: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(x), size=len(x))
        if len(np.unique(idx)) < 3:
            continue
        ba, bb, bc = np.polyfit(x[idx], y[idx], deg=2)
        if ba > 0:
            bn = -bb / (2.0 * ba)
            bl = bc - (bb * bb) / (4.0 * ba)
            boot_n.append(float(np.exp(bn)))
            boot_l.append(float(np.exp(bl)))

    n_opt = float(np.exp(log_n_opt))
    l_opt = float(np.exp(log_l_opt))
    n_ci = (float(np.percentile(boot_n, 2.5)), float(np.percentile(boot_n, 97.5))) if boot_n else (n_opt, n_opt)
    l_ci = (float(np.percentile(boot_l, 2.5)), float(np.percentile(boot_l, 97.5))) if boot_l else (l_opt, l_opt)
    return IsoFLOPFit(
        budget_flops=float(budget_flops),
        n_opt=n_opt,
        loss_opt=l_opt,
        curvature=float(a),
        n_opt_ci95=n_ci,
        loss_opt_ci95=l_ci,
    )


def fit_chinchilla_surface(
    params: np.ndarray,
    tokens: np.ndarray,
    losses: np.ndarray,
    huber_delta: float = 1e-3,
) -> dict[str, float]:
    """Fit L(N, D) = E + A * N^(-alpha) + B * D^(-beta) via multi-start L-BFGS on Huber loss in log-space."""
    log_n = np.log(np.asarray(params, dtype=np.float64))
    log_d = np.log(np.asarray(tokens, dtype=np.float64))
    log_l = np.log(np.asarray(losses, dtype=np.float64))

    def obj(theta: np.ndarray) -> float:
        e, a, b, alpha, beta = theta
        pred_log_l = np.logaddexp(np.logaddexp(e, a - alpha * log_n), b - beta * log_d)
        r = pred_log_l - log_l
        abs_r = np.abs(r)
        huber = np.where(abs_r <= huber_delta, 0.5 * r * r, huber_delta * (abs_r - 0.5 * huber_delta))
        return float(np.sum(huber))

    best_res = None
    for alpha0 in (0.25, 0.35, 0.50):
        for beta0 in (0.25, 0.35, 0.50):
            x0 = np.array([0.0, 5.0, 5.0, alpha0, beta0], dtype=np.float64)
            bounds = [(-5.0, 3.0), (-5.0, 25.0), (-5.0, 25.0), (0.05, 1.5), (0.05, 1.5)]
            res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res

    assert best_res is not None
    e, a, b, alpha, beta = best_res.x
    return {
        "E": float(np.exp(e)),
        "A": float(np.exp(a)),
        "B": float(np.exp(b)),
        "alpha": float(alpha),
        "beta": float(beta),
        "huber_loss": float(best_res.fun),
    }
