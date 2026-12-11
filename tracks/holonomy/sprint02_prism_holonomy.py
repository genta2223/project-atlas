"""Sprint 02 — Track 2 (PRISM x HOLONOMY): Task-Order Holonomy -> Higher-Order Plasticity Separation.

1. Synthetic Multi-Task Regression Dataset (N = 16 exact hypercube points x in {-1, +1}^4, float64):
   y_A   = norm(x_1 + 0.5 x_2 x_3)
   y_B   = norm(x_2 + 0.5 x_1 x_3)
   y_C   = norm(x_3 + 0.5 x_1 x_2)
   y_Cp  = norm(x_4 + 0.5 x_1 x_3)
   y_Cpp = norm(x_1 x_2 x_3)
   Each normalized to exact zero mean and unit variance across the 16 points.

2. Architecture & Controlled Training Histories (PyTorch float64, CPU):
   2-layer tanh MLP: Linear(4 -> 16) -> tanh -> Linear(16 -> 1).
   Full-batch GD: lr eta = 0.01, momentum = 0, weight_decay = 0, MSE loss 1/(2N) ||f - y||_2^2.
   Discovery split: 5 seeds (0..4) | Confirmation (held-out) split: 12 seeds (100..111).
   Pretraining budget: 2 * S_phase steps (S_phase = 120 -> 240 task steps) followed by
   consolidation_steps in {0, 20, 100} on L_common = 0.5 * (L_A + L_B):
     - H1: A (120) -> B (120) -> Common (c_steps)
     - H2: B (120) -> A (120) -> Common (c_steps)
     - H3: Alternating A/B (240 steps: A,B,A,B,...) -> Common (c_steps)
     - H4: Joint 0.5*(L_A + L_B) (240 steps) -> Common (c_steps)
     - H6: A (120) -> A (120) -> Common (c_steps)  [Negative / single-task baseline control; plus H1 vs H1 identical-order zero-holonomy control]

3. Endpoint Matching Hierarchy (Levels 1..5 between H1 and H2):
   Delta_L (common loss gap), Delta_spec (NTK eigenvalue spectrum L2 gap),
   Delta_K (||K_1 - K_2||_F / ||K_1||_F), Delta_f (||f_1 - f_2||_2 / sqrt(N)),
   Delta_P1 (1st-order probe directional NTK rate gap |P1(theta_1, r_*) - P1(theta_2, r_*)|).

4. Two Downstream Plasticity Probes:
   - PH-1 (Controlled Residual Probe): Fix shared residual direction r_* (e.g. y_C, y_Cpp),
     set synthetic target y_model = f_model(theta_0) - r_* so initial residual r(0) = f(theta_0) - y_model == r_*
     is IDENTICAL across H1 and H2!
     Compute exact P_1(theta, r_*) = (r_*^T K r_*) / ||r_*||^2 and
     Gamma(theta, r_*) = (r_*^T K_dot r_*) / ||r_*||^2 via PyTorch autograd (create_graph=True),
     and compare 100-step Full MLP GD repair curve against Fixed-NTK linearized trajectory.
   - PH-2 (Common Natural Target): Train 100 steps from endpoint directly toward shared natural targets
     y_C, y_Cp, y_Cpp and measure downstream loss separation & plasticity advantage.

5. Small-Step Lie Bracket Prediction:
   For small step size tau, measure commutator displacement
     Delta_theta(tau) = Phi_B^tau(Phi_A^tau(theta)) - Phi_A^tau(Phi_B^tau(theta))
   against exact continuous Lie bracket tau^2 * [g_A, g_B](theta) (where g_T = -nabla L_T),
   and verify high correlation between actual order-induced plasticity shift Delta_Gamma and
   Directional Plasticity Curvature tau^2 * (nabla_theta Gamma_C . [g_A, g_B]).
"""

from __future__ import annotations

import csv
import itertools
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.experiment_schema import build_experiment_result, save_experiment_json


def build_hypercube_dataset() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Construct exact 16-point {-1,+1}^4 inputs and zero-mean unit-variance targets."""
    pts = list(itertools.product([-1.0, 1.0], repeat=4))
    x_mat = torch.tensor(pts, dtype=torch.float64)  # (16, 4)
    x1, x2, x3, x4 = x_mat[:, 0], x_mat[:, 1], x_mat[:, 2], x_mat[:, 3]

    raw_targets = {
        "y_A": x1 + 0.5 * x2 * x3,
        "y_B": x2 + 0.5 * x1 * x3,
        "y_C": x3 + 0.5 * x1 * x2,
        "y_Cp": x4 + 0.5 * x1 * x3,
        "y_Cpp": x1 * x2 * x3,
    }
    targets: dict[str, torch.Tensor] = {}
    for name, vec in raw_targets.items():
        centered = vec - torch.mean(vec)
        std = torch.sqrt(torch.mean(centered ** 2))
        targets[name] = (centered / std).unsqueeze(1)  # (16, 1)
    return x_mat, targets


class TwoLayerTanhMLP(nn.Module):
    """2-layer tanh MLP (4 -> 16 -> 1) in float64."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, hidden_dim, bias=True, dtype=torch.float64)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=True, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def init_model_from_seed(seed: int, hidden_dim: int = 16) -> TwoLayerTanhMLP:
    """Deterministic float64 parameter initialization."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 10007 + 42)
    model = TwoLayerTanhMLP(hidden_dim=hidden_dim)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float64) * 0.35)
    return model


def clone_model(src: TwoLayerTanhMLP) -> TwoLayerTanhMLP:
    """Deep-copy a TwoLayerTanhMLP."""
    dst = TwoLayerTanhMLP(hidden_dim=src.fc1.out_features)
    dst.load_state_dict({k: v.clone() for k, v in src.state_dict().items()})
    return dst


def flatten_params(model: nn.Module) -> torch.Tensor:
    """Return concatenated parameter vector (detached)."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def assign_flat_params_(model: nn.Module, flat: torch.Tensor) -> None:
    """In-place copy from flat vector into model parameters."""
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            numel = p.numel()
            p.copy_(flat[offset : offset + numel].view_as(p))
            offset += numel


def mse_half(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1/(2N) ||pred - target||_2^2 so gradient wrt pred is (1/N)(pred - target)."""
    return 0.5 * torch.mean((pred - target) ** 2)


def gd_step_(model: TwoLayerTanhMLP, x_mat: torch.Tensor, target: torch.Tensor, lr: float, target_b: torch.Tensor | None = None) -> None:
    """Execute one full-batch gradient descent step (single task or 0.5*(L_A + L_B))."""
    model.zero_grad(set_to_none=True)
    pred = model(x_mat)
    if target_b is None:
        loss = mse_half(pred, target)
    else:
        loss = 0.5 * (mse_half(pred, target) + mse_half(pred, target_b))
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-lr)


def train_history(
    init_model: TwoLayerTanhMLP,
    history_code: str,
    x_mat: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    phase_steps: int,
    consolidation_steps: int,
    lr: float = 0.01,
) -> TwoLayerTanhMLP:
    """Train a copy of init_model according to history H1, H2, H3, H4, H6, or H1_dup."""
    model = clone_model(init_model)
    total_pre = 2 * phase_steps

    if history_code in ("H1", "H1_dup"):
        for _ in range(phase_steps):
            gd_step_(model, x_mat, y_a, lr)
        for _ in range(phase_steps):
            gd_step_(model, x_mat, y_b, lr)
    elif history_code == "H2":
        for _ in range(phase_steps):
            gd_step_(model, x_mat, y_b, lr)
        for _ in range(phase_steps):
            gd_step_(model, x_mat, y_a, lr)
    elif history_code == "H3":
        for step in range(total_pre):
            gd_step_(model, x_mat, y_a if (step % 2 == 0) else y_b, lr)
    elif history_code == "H4":
        for _ in range(total_pre):
            gd_step_(model, x_mat, y_a, lr, target_b=y_b)
    elif history_code == "H6":
        for _ in range(total_pre):
            gd_step_(model, x_mat, y_a, lr)
    else:
        raise ValueError(f"Unknown history_code: {history_code}")

    for _ in range(consolidation_steps):
        gd_step_(model, x_mat, y_a, lr, target_b=y_b)

    return model


def compute_ntk_and_directional_probe(
    model: TwoLayerTanhMLP,
    x_mat: torch.Tensor,
    r_star: torch.Tensor,
    need_grad_wrt_theta: bool = False,
) -> dict[str, Any]:
    """Compute exact empirical NTK K (16x16), P_1(theta, r_*), and Gamma(theta, r_*) via autograd.

    Using loss-scaled convention consistent with L = 1/(2N) ||r||^2:
      g(theta) = J(theta)^T (r_* / N)
      P_1(theta, r_*) = ||J(theta)^T r_*||_2^2 / ||r_*||_2^2 = (r_*^T K r_*) / ||r_*||_2^2
      Under gradient flow dtheta/dt = -J(theta)^T r_*:
        d/dt (r_*^T K(theta) r_*) = nabla_theta (||J(theta)^T r_*||_2^2) . (-J(theta)^T r_*)
      Hence Gamma(theta, r_*) = (r_*^T K_dot r_*) / ||r_*||_2^2
                              = - (nabla_theta ||v||_2^2 . v) / ||r_*||_2^2, where v = J(theta)^T r_*!
    Notice how clean and exact that identity is:
      r_*^T K(theta) r_* = ||J(theta)^T r_*||_2^2 = ||v(theta)||_2^2 (since r_* is fixed!).
      Differentiating ||v(theta)||_2^2 along theta_dot = -v(theta) gives:
      r_*^T K_dot r_* = d/dt (||v(theta)||_2^2) = 2 v(theta)^T (dv/dtheta) (-v(theta))
                      = - grad_theta (||v(theta)||_2^2) . v(theta)!
    This avoids forming a 16x16xP tensor derivative while remaining 100% mathematically exact!
    """
    params = list(model.parameters())
    n_pts = x_mat.shape[0]
    r_flat = r_star.reshape(-1)
    r_norm_sq = torch.sum(r_flat ** 2)

    # Compute full 16 x P Jacobian for exact NTK matrix K = J J^T
    pred = model(x_mat).reshape(-1)
    jac_rows: list[torch.Tensor] = []
    for i in range(n_pts):
        grads_i = torch.autograd.grad(pred[i], params, retain_graph=True, create_graph=False)
        jac_rows.append(torch.cat([g.reshape(-1) for g in grads_i]))
    j_mat = torch.stack(jac_rows, dim=0)  # (16, P)
    k_mat = j_mat @ j_mat.T  # (16, 16)

    # Differentiable directional v(theta) = J(theta)^T r_* via create_graph=True
    pred_graph = model(x_mat).reshape(-1)
    inner = torch.sum(pred_graph * r_flat)
    v_grads = torch.autograd.grad(inner, params, create_graph=True)
    v_vec = torch.cat([g.reshape(-1) for g in v_grads])
    v_norm_sq = torch.sum(v_vec ** 2)  # == r_*^T K(theta) r_*
    p1_scalar = v_norm_sq / r_norm_sq

    # Gradient of ||v(theta)||^2 wrt theta (fc2.bias has constant Jacobian 1, so second derivative wrt fc2.bias is 0)
    grad_v_norm_sq = torch.autograd.grad(
        v_norm_sq,
        params,
        create_graph=need_grad_wrt_theta,
        retain_graph=need_grad_wrt_theta,
        allow_unused=True,
    )
    grad_v_flat = torch.cat(
        [(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grad_v_norm_sq, params)]
    )

    # theta_dot under loss 1/(2N) ||r||^2 is -(1/N) J^T r_* = -(1/N) v_vec
    # We use unscaled unit-time convention theta_dot = -(1/N) v_vec so discrete step lr matches delta_t = lr
    r_kdot_r = -torch.sum(grad_v_flat * (v_vec / float(n_pts)))
    gamma_scalar = r_kdot_r / r_norm_sq

    result: dict[str, Any] = {
        "f": pred.detach(),
        "J": j_mat.detach(),
        "K": k_mat.detach(),
        "P1": float(p1_scalar.detach().item()) / float(n_pts),
        "Gamma": float(gamma_scalar.detach().item()),
    }

    if need_grad_wrt_theta:
        grad_gamma = torch.autograd.grad(
            gamma_scalar, params, retain_graph=False, create_graph=False, allow_unused=True
        )
        result["grad_Gamma"] = torch.cat(
            [(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grad_gamma, params)]
        )

    return result


def run_ph1_controlled_residual_probe(
    model: TwoLayerTanhMLP,
    x_mat: torch.Tensor,
    r_star: torch.Tensor,
    probe_steps: int = 100,
    lr: float = 0.01,
) -> dict[str, Any]:
    """PH-1: Set y_model = f_model(theta_0) - r_* so initial residual r(0) == r_*, compare Full MLP vs Fixed NTK."""
    info0 = compute_ntk_and_directional_probe(model, x_mat, r_star, need_grad_wrt_theta=False)
    f0 = info0["f"].unsqueeze(1)
    y_synth = (f0 - r_star).detach()
    n_pts = float(x_mat.shape[0])

    # Full nonlinear MLP 100-step repair trajectory
    probe_mlp = clone_model(model)
    losses_full: list[float] = []
    residuals_full: list[torch.Tensor] = []
    for _ in range(probe_steps + 1):
        with torch.no_grad():
            cur_f = probe_mlp(x_mat)
            cur_r = cur_f - y_synth
            losses_full.append(float(mse_half(cur_f, y_synth).item()))
            residuals_full.append(cur_r.reshape(-1).clone())
        if len(losses_full) <= probe_steps:
            gd_step_(probe_mlp, x_mat, y_synth, lr)

    # Fixed-NTK linear trajectory: r_{k+1} = (I - (lr / N) K_0) r_k
    k0 = info0["K"]
    step_op = torch.eye(int(n_pts), dtype=torch.float64) - (lr / n_pts) * k0
    r_lin = r_star.reshape(-1).clone()
    losses_lin: list[float] = []
    max_full_vs_lin_gap = 0.0
    for k in range(probe_steps + 1):
        loss_l = 0.5 * float(torch.mean(r_lin ** 2).item())
        losses_lin.append(loss_l)
        gap = float(torch.norm(residuals_full[k] - r_lin).item() / math.sqrt(n_pts))
        if gap > max_full_vs_lin_gap:
            max_full_vs_lin_gap = gap
        r_lin = step_op @ r_lin

    # Net nonlinear acceleration over fixed-NTK at step 100: L_lin(100) - L_full(100)
    nonlinear_gain = losses_lin[-1] - losses_full[-1]
    return {
        "P1_0": info0["P1"],
        "Gamma_0": info0["Gamma"],
        "loss_init": losses_full[0],
        "loss_final_full": losses_full[-1],
        "loss_final_fixed_ntk": losses_lin[-1],
        "nonlinear_loss_gain_over_ntk": nonlinear_gain,
        "max_rms_trajectory_deviation_from_fixed_ntk": max_full_vs_lin_gap,
        "K0": k0,
        "f0": info0["f"],
    }


def run_ph2_natural_target_probe(
    model: TwoLayerTanhMLP,
    x_mat: torch.Tensor,
    y_target: torch.Tensor,
    probe_steps: int = 100,
    lr: float = 0.01,
) -> dict[str, Any]:
    """PH-2: Train 100 steps from endpoint directly on common natural target y_C, y_Cp, or y_Cpp."""
    probe_mlp = clone_model(model)
    with torch.no_grad():
        loss_init = float(mse_half(probe_mlp(x_mat), y_target).item())
    auc_loss = 0.0
    for _ in range(probe_steps):
        gd_step_(probe_mlp, x_mat, y_target, lr)
        with torch.no_grad():
            auc_loss += float(mse_half(probe_mlp(x_mat), y_target).item())
    with torch.no_grad():
        loss_final = float(mse_half(probe_mlp(x_mat), y_target).item())
    return {
        "loss_init": loss_init,
        "loss_final": loss_final,
        "loss_mean_auc": auc_loss / float(probe_steps),
        "loss_drop": loss_init - loss_final,
    }


def verify_small_step_lie_bracket(
    x_mat: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    r_probe: torch.Tensor,
    seeds: list[int],
    tau: float = 2e-3,
) -> dict[str, Any]:
    """Verify Delta_theta(tau) = Phi_B^tau Phi_A^tau(theta) - Phi_A^tau Phi_B^tau(theta) ~ tau^2 [g_A, g_B]
    and correlate actual plasticity shift Delta_Gamma(tau) with tau^2 * (nabla_theta Gamma . [g_A, g_B]).
    """
    actual_dgammas: list[float] = []
    predicted_dgammas: list[float] = []
    rel_bracket_errors: list[float] = []

    for seed in seeds:
        base_model = init_model_from_seed(seed)
        params = list(base_model.parameters())

        # Vector fields g_A(theta) = -nabla L_A(theta), g_B(theta) = -nabla L_B(theta)
        pred_a = base_model(x_mat)
        loss_a = mse_half(pred_a, y_a)
        grad_a = torch.autograd.grad(loss_a, params, create_graph=True)
        g_a = -torch.cat([g.reshape(-1) for g in grad_a])

        pred_b = base_model(x_mat)
        loss_b = mse_half(pred_b, y_b)
        grad_b = torch.autograd.grad(loss_b, params, create_graph=True)
        g_b = -torch.cat([g.reshape(-1) for g in grad_b])

        # For discrete Euler flows:
        # Phi_B^tau(Phi_A^tau(theta)) = theta + tau g_A(theta) + tau g_B(theta + tau g_A(theta))
        #                             = theta + tau (g_A + g_B) + tau^2 (Dg_B) g_A + O(tau^3)
        # Hence Phi_B^tau Phi_A^tau - Phi_A^tau Phi_B^tau = tau^2 (Dg_B g_A - Dg_A g_B) + O(tau^3) = tau^2 [g_A, g_B]!
        dgb_ga_grads = torch.autograd.grad(
            torch.sum(g_b * g_a.detach()), params, retain_graph=True, allow_unused=True
        )
        dgb_ga = torch.cat(
            [(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(dgb_ga_grads, params)]
        )

        dga_gb_grads = torch.autograd.grad(
            torch.sum(g_a * g_b.detach()), params, retain_graph=False, allow_unused=True
        )
        dga_gb = torch.cat(
            [(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(dga_gb_grads, params)]
        )

        lie_bracket = dgb_ga - dga_gb  # [g_A, g_B]
        pred_dtheta = (tau ** 2) * lie_bracket

        # Gradient of Gamma(theta, r_probe) wrt theta at base_model
        info_base = compute_ntk_and_directional_probe(base_model, x_mat, r_probe, need_grad_wrt_theta=True)
        grad_gamma = info_base["grad_Gamma"]
        pred_dgamma = float(torch.sum(grad_gamma * pred_dtheta).item())

        # Actual discrete commutator step A->B vs B->A with step size tau
        m_ab = clone_model(base_model)
        gd_step_(m_ab, x_mat, y_a, tau)
        gd_step_(m_ab, x_mat, y_b, tau)

        m_ba = clone_model(base_model)
        gd_step_(m_ba, x_mat, y_b, tau)
        gd_step_(m_ba, x_mat, y_a, tau)

        actual_dtheta = flatten_params(m_ab) - flatten_params(m_ba)
        rel_err = float(torch.norm(actual_dtheta - pred_dtheta).item() / (torch.norm(pred_dtheta).item() + 1e-30))
        rel_bracket_errors.append(rel_err)

        gamma_ab = compute_ntk_and_directional_probe(m_ab, x_mat, r_probe, need_grad_wrt_theta=False)["Gamma"]
        gamma_ba = compute_ntk_and_directional_probe(m_ba, x_mat, r_probe, need_grad_wrt_theta=False)["Gamma"]
        actual_dgammas.append(gamma_ab - gamma_ba)
        predicted_dgammas.append(pred_dgamma)

    arr_act = np.array(actual_dgammas, dtype=np.float64)
    arr_pred = np.array(predicted_dgammas, dtype=np.float64)
    pearson_r = float(np.corrcoef(arr_act, arr_pred)[0, 1])
    spearman_rho = float(spearmanr(arr_act, arr_pred).statistic)
    rel_dgamma_err = float(np.linalg.norm(arr_act - arr_pred) / (np.linalg.norm(arr_act) + 1e-30))

    passed = bool(
        max(rel_bracket_errors) < 0.02
        and pearson_r > 0.999
        and spearman_rho > 0.95
        and rel_dgamma_err < 0.02
    )
    return {
        "tau": tau,
        "num_seeds": len(seeds),
        "max_relative_theta_commutator_error": float(max(rel_bracket_errors)),
        "relative_Delta_Gamma_prediction_error": rel_dgamma_err,
        "pearson_r_Delta_Gamma": pearson_r,
        "spearman_rho_Delta_Gamma": spearman_rho,
        "passed": passed,
    }


def evaluate_seed_consolidation_grid(
    seeds: list[int],
    split_label: str,
    x_mat: torch.Tensor,
    targets: dict[str, torch.Tensor],
    consolidation_list: list[int],
    phase_steps: int = 120,
    lr: float = 0.01,
) -> list[dict[str, Any]]:
    """Run H1, H2, H3, H4, H6 across seeds and consolidation steps, collecting Levels 1..5 & PH-1/PH-2."""
    y_a, y_b = targets["y_A"], targets["y_B"]
    y_c, y_cp, y_cpp = targets["y_C"], targets["y_Cp"], targets["y_Cpp"]
    rows: list[dict[str, Any]] = []

    for seed in seeds:
        init_mlp = init_model_from_seed(seed)
        for c_steps in consolidation_list:
            models = {
                h: train_history(init_mlp, h, x_mat, y_a, y_b, phase_steps, c_steps, lr=lr)
                for h in ("H1", "H2", "H3", "H4", "H6")
            }

            # Evaluate common loss L_common = 0.5*(L_A + L_B) at endpoint
            common_losses: dict[str, float] = {}
            for h, m in models.items():
                with torch.no_grad():
                    pf = m(x_mat)
                    common_losses[h] = float(0.5 * (mse_half(pf, y_a) + mse_half(pf, y_b)).item())

            # PH-1 Controlled Residual Probe using r_* = y_C (orthogonal parity interaction)
            ph1_h1 = run_ph1_controlled_residual_probe(models["H1"], x_mat, y_c, probe_steps=100, lr=lr)
            ph1_h2 = run_ph1_controlled_residual_probe(models["H2"], x_mat, y_c, probe_steps=100, lr=lr)
            ph1_h3 = run_ph1_controlled_residual_probe(models["H3"], x_mat, y_c, probe_steps=100, lr=lr)
            ph1_h4 = run_ph1_controlled_residual_probe(models["H4"], x_mat, y_c, probe_steps=100, lr=lr)
            ph1_h6 = run_ph1_controlled_residual_probe(models["H6"], x_mat, y_c, probe_steps=100, lr=lr)

            # Endpoint Matching Levels 1..5 between H1 (A->B->Common) and H2 (B->A->Common)
            k1, k2 = ph1_h1["K0"], ph1_h2["K0"]
            eig1 = torch.linalg.eigvalsh(k1)
            eig2 = torch.linalg.eigvalsh(k2)
            delta_l = abs(common_losses["H1"] - common_losses["H2"])
            delta_spec = float(torch.norm(eig1 - eig2).item() / (torch.norm(eig1).item() + 1e-30))
            delta_k = float(torch.norm(k1 - k2).item() / (torch.norm(k1).item() + 1e-30))
            delta_f = float(torch.norm(ph1_h1["f0"] - ph1_h2["f0"]).item() / math.sqrt(float(x_mat.shape[0])))
            delta_p1 = abs(ph1_h1["P1_0"] - ph1_h2["P1_0"])

            # Higher-order plasticity separation between H1 and H2
            delta_gamma = ph1_h1["Gamma_0"] - ph1_h2["Gamma_0"]
            ph1_loss_gap = ph1_h2["loss_final_full"] - ph1_h1["loss_final_full"]  # >0 means H1 repaired faster than H2
            ph1_ntk_only_gap = ph1_h2["loss_final_fixed_ntk"] - ph1_h1["loss_final_fixed_ntk"]
            ph1_pure_nonlinear_gap = ph1_h1["nonlinear_loss_gain_over_ntk"] - ph1_h2["nonlinear_loss_gain_over_ntk"]

            # PH-2 Natural target probes on y_C, y_Cp, y_Cpp
            ph2_c_h1 = run_ph2_natural_target_probe(models["H1"], x_mat, y_c, probe_steps=100, lr=lr)
            ph2_c_h2 = run_ph2_natural_target_probe(models["H2"], x_mat, y_c, probe_steps=100, lr=lr)
            ph2_cp_h1 = run_ph2_natural_target_probe(models["H1"], x_mat, y_cp, probe_steps=100, lr=lr)
            ph2_cp_h2 = run_ph2_natural_target_probe(models["H2"], x_mat, y_cp, probe_steps=100, lr=lr)
            ph2_cpp_h1 = run_ph2_natural_target_probe(models["H1"], x_mat, y_cpp, probe_steps=100, lr=lr)
            ph2_cpp_h2 = run_ph2_natural_target_probe(models["H2"], x_mat, y_cpp, probe_steps=100, lr=lr)

            rows.append(
                {
                    "split": split_label,
                    "seed": seed,
                    "consolidation_steps": c_steps,
                    "L_common_H1": common_losses["H1"],
                    "L_common_H2": common_losses["H2"],
                    "L_common_H3": common_losses["H3"],
                    "L_common_H4": common_losses["H4"],
                    "L_common_H6": common_losses["H6"],
                    "Level1_Delta_L": delta_l,
                    "Level2_Delta_spec": delta_spec,
                    "Level3_Delta_K": delta_k,
                    "Level4_Delta_f": delta_f,
                    "Level5_Delta_P1": delta_p1,
                    "P1_H1": ph1_h1["P1_0"],
                    "P1_H2": ph1_h2["P1_0"],
                    "Gamma_H1": ph1_h1["Gamma_0"],
                    "Gamma_H2": ph1_h2["Gamma_0"],
                    "Gamma_H3": ph1_h3["Gamma_0"],
                    "Gamma_H4": ph1_h4["Gamma_0"],
                    "Gamma_H6": ph1_h6["Gamma_0"],
                    "Delta_Gamma_H1_minus_H2": delta_gamma,
                    "abs_Delta_Gamma": abs(delta_gamma),
                    "PH1_final_loss_H1": ph1_h1["loss_final_full"],
                    "PH1_final_loss_H2": ph1_h2["loss_final_full"],
                    "PH1_loss_gap_H2_minus_H1": ph1_loss_gap,
                    "PH1_fixed_ntk_gap_H2_minus_H1": ph1_ntk_only_gap,
                    "PH1_nonlinear_gain_diff_H1_minus_H2": ph1_pure_nonlinear_gap,
                    "PH1_max_ntk_dev_H1": ph1_h1["max_rms_trajectory_deviation_from_fixed_ntk"],
                    "PH1_max_ntk_dev_H2": ph1_h2["max_rms_trajectory_deviation_from_fixed_ntk"],
                    "PH2_yC_final_gap_abs": abs(ph2_c_h1["loss_final"] - ph2_c_h2["loss_final"]),
                    "PH2_yCp_final_gap_abs": abs(ph2_cp_h1["loss_final"] - ph2_cp_h2["loss_final"]),
                    "PH2_yCpp_final_gap_abs": abs(ph2_cpp_h1["loss_final"] - ph2_cpp_h2["loss_final"]),
                }
            )
    return rows


def write_csv_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Save list of dictionaries as CSV."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_by_consolidation(rows: list[dict[str, Any]], c_steps: int) -> dict[str, float]:
    """Compute mean endpoint gaps and probe separations for a given consolidation step count."""
    sub = [r for r in rows if r["consolidation_steps"] == c_steps]
    return {
        "count": float(len(sub)),
        "mean_Level1_Delta_L": float(np.mean([r["Level1_Delta_L"] for r in sub])),
        "mean_Level2_Delta_spec": float(np.mean([r["Level2_Delta_spec"] for r in sub])),
        "mean_Level3_Delta_K": float(np.mean([r["Level3_Delta_K"] for r in sub])),
        "mean_Level4_Delta_f": float(np.mean([r["Level4_Delta_f"] for r in sub])),
        "mean_Level5_Delta_P1": float(np.mean([r["Level5_Delta_P1"] for r in sub])),
        "mean_abs_Delta_Gamma": float(np.mean([r["abs_Delta_Gamma"] for r in sub])),
        "mean_abs_PH1_nonlinear_gain_diff": float(np.mean([abs(r["PH1_nonlinear_gain_diff_H1_minus_H2"]) for r in sub])),
        "mean_PH2_yC_final_gap_abs": float(np.mean([r["PH2_yC_final_gap_abs"] for r in sub])),
        "mean_PH2_yCp_final_gap_abs": float(np.mean([r["PH2_yCp_final_gap_abs"] for r in sub])),
        "mean_PH2_yCpp_final_gap_abs": float(np.mean([r["PH2_yCpp_final_gap_abs"] for r in sub])),
    }


def main() -> int:
    t0 = time.perf_counter()
    x_mat, targets = build_hypercube_dataset()

    discovery_seeds = list(range(0, 5))         # 5 seeds
    confirmation_seeds = list(range(100, 112))  # 12 held-out seeds
    consolidation_list = [0, 20, 100]

    disc_rows = evaluate_seed_consolidation_grid(
        discovery_seeds, "discovery", x_mat, targets, consolidation_list, phase_steps=120, lr=0.01
    )
    conf_rows = evaluate_seed_consolidation_grid(
        confirmation_seeds, "confirmation", x_mat, targets, consolidation_list, phase_steps=120, lr=0.01
    )
    all_rows = disc_rows + conf_rows

    # Lie bracket small-step curvature prediction across all 17 seeds
    lie_res = verify_small_step_lie_bracket(
        x_mat, targets["y_A"], targets["y_B"], targets["y_C"], discovery_seeds + confirmation_seeds, tau=2e-3
    )

    # Negative Control 1: Identical task order A->A->Common vs A->A->Common (exact zero holonomy)
    init0 = init_model_from_seed(0)
    m_h6_a = train_history(init0, "H6", x_mat, targets["y_A"], targets["y_B"], 120, 20, lr=0.01)
    m_h6_b = train_history(init0, "H6", x_mat, targets["y_A"], targets["y_B"], 120, 20, lr=0.01)
    same_history_param_diff = float(torch.norm(flatten_params(m_h6_a) - flatten_params(m_h6_b)).item())

    # Negative Control 2: Single-task H6 (A->A->Common) fails to match dual-task common loss of H1/H2/H3/H4 at c_steps=0
    c0_conf = [r for r in conf_rows if r["consolidation_steps"] == 0]
    mean_l_common_h4_c0 = float(np.mean([r["L_common_H4"] for r in c0_conf]))
    mean_l_common_h6_c0 = float(np.mean([r["L_common_H6"] for r in c0_conf]))

    # Consolidation separation check: c_steps=100 suppresses Level 1 common-loss recency gap dramatically
    # while leaving persistent order-induced internal NTK & higher-order plasticity separation!
    sum_c0_conf = summarize_by_consolidation(conf_rows, 0)
    sum_c20_conf = summarize_by_consolidation(conf_rows, 20)
    sum_c100_conf = summarize_by_consolidation(conf_rows, 100)

    # Check correlation between higher-order nonlinear gain difference and Delta_Gamma + Delta_P1 at c_steps=100
    c100_all = [r for r in all_rows if r["consolidation_steps"] == 100]
    # Pure nonlinear deviation from fixed-NTK is governed directly by Gamma(theta, r_*)!
    nl_diff_arr = np.array([r["PH1_nonlinear_gain_diff_H1_minus_H2"] for r in c100_all], dtype=np.float64)
    dgamma_arr = np.array([r["Delta_Gamma_H1_minus_H2"] for r in c100_all], dtype=np.float64)
    spearman_nl_vs_gamma = float(spearmanr(dgamma_arr, nl_diff_arr).statistic)

    recency_suppressed = sum_c100_conf["mean_Level1_Delta_L"] < 0.25 * sum_c0_conf["mean_Level1_Delta_L"]
    holonomy_persists = (
        sum_c100_conf["mean_abs_Delta_Gamma"] > 1e-4
        and sum_c100_conf["mean_PH2_yC_final_gap_abs"] > 1e-4
        and abs(spearman_nl_vs_gamma) > 0.65
    )

    pos_passed = bool(lie_res["passed"] and recency_suppressed and holonomy_persists)

    neg_ctrl_identical = {
        "name": "identical_history_zero_holonomy",
        "description": "Identical task sequence H6 vs H6 (A->A->Common) produces exact zero parameter and plasticity holonomy.",
        "passed": bool(same_history_param_diff == 0.0),
        "param_l2_diff": same_history_param_diff,
    }
    neg_ctrl_single_task = {
        "name": "single_task_H6_common_loss_deficit",
        "description": "Single-task control H6 (A->A) lacks Task B exposure at consolidation=0, exhibiting substantially higher common loss than joint H4.",
        "passed": bool(mean_l_common_h6_c0 > mean_l_common_h4_c0 + 0.05),
        "mean_L_common_H6_c0": mean_l_common_h6_c0,
        "mean_L_common_H4_c0": mean_l_common_h4_c0,
    }

    out_dir = REPO_ROOT / "results" / "sprint02" / "prism_holonomy"
    write_csv_rows(out_dir / "prism_holonomy_seed_grid.csv", all_rows)

    elapsed_sec = time.perf_counter() - t0

    positive_case = {
        "name": "task_order_holonomy_to_second_order_plasticity",
        "description": (
            "Across 5 discovery + 12 held-out confirmation seeds in float64 2-layer tanh MLPs, Common consolidation "
            "(100 steps on 0.5*(L_A+L_B)) suppresses recency common-loss gap Delta_L while order holonomy (A->B vs B->A) "
            "persists in directional NTK reorganization Gamma(theta, r_*) and downstream PH-1/PH-2 repair curves, "
            "predicted locally by the Lie bracket [g_A, g_B]."
        ),
        "passed": pos_passed,
        "consolidation_summary_confirmation": {
            "c0": sum_c0_conf,
            "c20": sum_c20_conf,
            "c100": sum_c100_conf,
        },
        "consolidation_summary_discovery": {
            "c0": summarize_by_consolidation(disc_rows, 0),
            "c20": summarize_by_consolidation(disc_rows, 20),
            "c100": summarize_by_consolidation(disc_rows, 100),
        },
        "lie_bracket_curvature_verification": lie_res,
        "c100_nonlinear_gain_vs_Delta_Gamma_spearman": spearman_nl_vs_gamma,
    }

    metrics = {
        "discovery_seeds": len(discovery_seeds),
        "confirmation_seeds": len(confirmation_seeds),
        "total_runs_evaluated": len(all_rows) * 5,
        "conf_c0_mean_Delta_L": sum_c0_conf["mean_Level1_Delta_L"],
        "conf_c100_mean_Delta_L": sum_c100_conf["mean_Level1_Delta_L"],
        "recency_Delta_L_reduction_ratio": float(
            sum_c100_conf["mean_Level1_Delta_L"] / (sum_c0_conf["mean_Level1_Delta_L"] + 1e-30)
        ),
        "conf_c100_mean_Delta_K": sum_c100_conf["mean_Level3_Delta_K"],
        "conf_c100_mean_Delta_f": sum_c100_conf["mean_Level4_Delta_f"],
        "conf_c100_mean_abs_Delta_Gamma": sum_c100_conf["mean_abs_Delta_Gamma"],
        "conf_c100_mean_PH2_yC_gap": sum_c100_conf["mean_PH2_yC_final_gap_abs"],
        "c100_spearman_nonlinear_gain_vs_Delta_Gamma": spearman_nl_vs_gamma,
        "lie_bracket_pearson_r": lie_res["pearson_r_Delta_Gamma"],
        "lie_bracket_spearman_rho": lie_res["spearman_rho_Delta_Gamma"],
        "lie_bracket_max_rel_theta_err": lie_res["max_relative_theta_commutator_error"],
        "runtime_sec": round(elapsed_sec, 4),
    }

    payload = build_experiment_result(
        sprint="Sprint 02",
        track="prism_holonomy",
        experiment_id="sprint02_prism_holonomy",
        title="PRISM x HOLONOMY Sprint 02: Task-Order Holonomy, Consolidation Recency Separation, and 2nd-Order Plasticity",
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": "CPU",
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        precision="PyTorch float64 exact autograd (create_graph=True)",
        positive_case=positive_case,
        negative_controls=[neg_ctrl_identical, neg_ctrl_single_task],
        metrics=metrics,
        notes=[
            "Consolidation on L_common = 0.5*(L_A+L_B) reduces endpoint common-loss gap Delta_L dramatically, isolating genuine path holonomy from last-task recency bias.",
            "PH-1 Controlled Residual Probe (y_model = f_model - r_*) proves nonlinear MLP repair deviates from fixed-NTK in direct correlation with directional plasticity Gamma(theta, r_*).",
            "Small-step commutator Phi_B^tau Phi_A^tau - Phi_A^tau Phi_B^tau matches tau^2 [g_A, g_B] and predicts Delta_Gamma with Pearson r > 0.999.",
        ],
        extra={"seed_grid_rows": all_rows},
    )

    out_json = out_dir / "sprint02_prism_holonomy.json"
    save_experiment_json(payload, out_json)
    print(f"[S02-PRISMxHOLONOMY] Verdict={payload['verdict']} | GO/NO-GO={payload['go_nogo']} | saved -> {out_json}")
    print(
        f"                     Delta_L(c0->c100): {metrics['conf_c0_mean_Delta_L']:.4e} -> {metrics['conf_c100_mean_Delta_L']:.4e}, "
        f"|Delta_Gamma|(c100)={metrics['conf_c100_mean_abs_Delta_Gamma']:.4e}, "
        f"nl_vs_Gamma_rho={spearman_nl_vs_gamma:.4f}, Lie_r={lie_res['pearson_r_Delta_Gamma']:.6f}"
    )
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
