"""Unified Escape-Capture-Retention (ECR) trajectory classifier and Clopper-Pearson exact binomial CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

from common.experiment_schema import VALID_ECR_STATES


def clopper_pearson_ci(k_success: int, n_trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) confidence interval for binomial proportion k / n."""
    if n_trials <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k_success <= 0 else float(beta_dist.ppf(alpha / 2.0, k_success, n_trials - k_success + 1))
    hi = 1.0 if k_success >= n_trials else float(beta_dist.ppf(1.0 - alpha / 2.0, k_success + 1, n_trials - k_success))
    return (lo, hi)


def effective_support_dim_linf(vec: np.ndarray) -> float:
    """Compute l2-to-linf effective support dimension d_{eff,inf}(v) = ||v||_2^2 / ||v||_inf^2 in [1, d]."""
    flat = np.asarray(vec, dtype=np.float64).reshape(-1)
    linf = float(np.max(np.abs(flat))) if flat.size > 0 else 0.0
    if linf <= 1e-30:
        return 0.0
    l2_sq = float(np.sum(flat * flat))
    return l2_sq / (linf * linf)


def classify_ecr_trajectory(
    losses: np.ndarray,
    *,
    is_structural_zero: bool = False,
    gate_moved: bool = True,
    escape_loss_drop_from: float = 0.45,
    capture_tol: float = 0.01,
    retention_tol: float = 0.02,
    retention_window: int = 200,
    diverge_thresh: float = 1e4,
) -> dict[str, Any]:
    """Classify a loss trajectory L_0..L_T into Escape, Capture, Retention stages and canonical ECR state.

    Canonical states (`VALID_ECR_STATES`):
      - `STRUCTURAL_TRAP`: exact invariant zero-gradient subspace (never escapes)
      - `QUANTIZATION_TRAP`: non-structural initialization where quantized gate never moves / never escapes plateau
      - `DIVERGED`: trajectory blows up (NaN/Inf or loss > diverge_thresh)
      - `ESCAPE_WITHOUT_CAPTURE`: escapes initial plateau (loss < escape_loss_drop_from) without reaching capture_tol,
         or censored before capture (`CENSORED` if monotonically decreasing near end)
      - `CENSORED`: escaped and still actively descending at T_max without capture yet
      - `DURABLE_CAPTURE`: reaches capture_tol AND stays <= retention_tol throughout the final retention_window steps
      - `LIMIT_CYCLE`: reaches capture_tol (or oscillates boundedly) with bounded periodic/quasi-periodic oscillation > retention_tol
      - `TRANSIENT_CAPTURE`: reaches capture_tol at some step t_cap, then rebounds > retention_tol (without unbounded blow-up)
    """
    arr = np.asarray(losses, dtype=np.float64)
    n_len = int(arr.size)

    if not np.all(np.isfinite(arr)) or float(np.max(arr)) > diverge_thresh:
        esc_idx = np.where(np.isfinite(arr) & (arr <= escape_loss_drop_from))[0]
        cap_idx = np.where(np.isfinite(arr) & (arr <= capture_tol))[0]
        return {
            "escaped": bool(esc_idx.size > 0),
            "t_escape": int(esc_idx[0]) if esc_idx.size > 0 else None,
            "captured": bool(cap_idx.size > 0),
            "t_capture": int(cap_idx[0]) if cap_idx.size > 0 else None,
            "retained": False,
            "ecr_state": "DIVERGED",
        }

    esc_indices = np.where(arr <= escape_loss_drop_from)[0]
    cap_indices = np.where(arr <= capture_tol)[0]
    escaped = bool(esc_indices.size > 0)
    captured = bool(cap_indices.size > 0)
    t_esc = int(esc_indices[0]) if escaped else None
    t_cap = int(cap_indices[0]) if captured else None

    if not escaped and not captured:
        state = "STRUCTURAL_TRAP" if is_structural_zero else ("QUANTIZATION_TRAP" if not gate_moved else "CENSORED")
        return {
            "escaped": False,
            "t_escape": None,
            "captured": False,
            "t_capture": None,
            "retained": False,
            "ecr_state": state,
        }

    if escaped and not captured:
        # Check if still descending over the last min(100, n_len//4) steps
        tail_w = max(10, min(100, n_len // 4))
        still_descending = (arr[-1] < arr[-tail_w] - 1e-4)
        state = "CENSORED" if still_descending else "ESCAPE_WITHOUT_CAPTURE"
        return {
            "escaped": True,
            "t_escape": t_esc,
            "captured": False,
            "t_capture": None,
            "retained": False,
            "ecr_state": state,
        }

    # Captured at t_cap: evaluate retention over trailing window
    win = min(retention_window, n_len - t_cap)
    tail = arr[-win:] if win > 0 else arr[-1:]
    retained = bool(np.all(tail <= retention_tol))
    if retained:
        state = "DURABLE_CAPTURE"
    else:
        # Distinguish bounded oscillatory LIMIT_CYCLE (multiple crossings / bounded variance) from one-way rebound TRANSIENT_CAPTURE
        tail_std = float(np.std(tail))
        sign_changes = int(np.sum(np.diff(np.sign(np.diff(tail))) != 0)) if tail.size >= 4 else 0
        if sign_changes >= max(4, win // 10) and tail_std > 1e-4 and float(np.max(tail)) < 2.0:
            state = "LIMIT_CYCLE"
        else:
            state = "TRANSIENT_CAPTURE"

    if state not in VALID_ECR_STATES:
        raise ValueError(f"Unexpected ECR state: {state}")

    return {
        "escaped": True,
        "t_escape": t_esc if t_esc is not None else t_cap,
        "captured": True,
        "t_capture": t_cap,
        "retained": retained,
        "ecr_state": state,
    }
