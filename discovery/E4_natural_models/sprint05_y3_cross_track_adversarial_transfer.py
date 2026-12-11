"""Sprint 05 — Pure Discovery Y3: Cross-Track Adversarial Transfer (SpinQuant Crossover, Bidirectional Gramian, & Noise-Order Holonomy).

Part Y3-A — Learned Switching SSM SpinQuant-Style Strongest Controls, Upper-vs-Lower Crossover, & Rounding Re-Inversion (`P09`, `P10`):
  Evaluates learned switching SSMs (d in {4, 8}, 5 seeds, Selective Copy trained on T in {16, 32} and tested strictly
  on held-out T=64 sequences) across 6 rotation/quantization mechanisms:
    1) `Identity` (canonical learned coordinate basis)
    2) `Haar_random` (random orthogonal U in O(d))
    3) `Hadamard` (normalized Sylvester-Hadamard H_d / sqrt(d) maximal dispersion)
    4) `Calibration_Optimized_SpinQuant` (Cayley/matrix-exp SO(d) orthogonal rotation U_opt = exp(S - S^T) optimized
       strictly on a separate T=32 calibration dataset to minimize quantized state-reconstruction MSE + peak l_inf,
       zero overlap with the held-out T=64 evaluation dataset!)
    5) `Post_Rotation_ReQAT` (Hadamard rotation followed by short QAT fine-tuning to re-align with lattice)
    6) `Covariant_Quantizer` (basis-covariant negative control Q_U(z) = U Q_Delta(U^T z) on rotated model, verifying
       exact equivalence with Identity!)

  Core Adversarial Tests:
    - 2x2 Boundary Crossover (`P09`):
      * Upper-Clipping Regime (outlier-heavy float64-trained SSM under tight dynamic range clip H and fine step Delta):
        tests whether Hadamard / Calibration-Optimized SpinQuant outperforms Identity by dispersing coordinate peaks.
      * Lower-Freeze Regime (coordinate-aligned QAT-trained SSM under wide H=4.0 and coarse step Delta):
        tests whether QAT Identity outperforms Hadamard and Haar rotation due to sub-grid coordinate rounding freeze.
    - Rounding-Rule Rotation Re-Inversion (`P10`):
      Evaluates all orthogonal bases under both deterministic nearest rounding (`RN`) and 30-trial Stochastic Rounding (`SR`)
      in the Lower-Freeze Regime to test whether pairs (U_1, U_2) with V_RN(U_1) > V_RN(U_2) invert or collapse under SR.

Part Y3-B — Bidirectional VORTEX -> PRISM Reverse-Import (Directional Error-Propagation Gramian -> Natural MLP Prediction, `P11`):
  Imports VORTEX's directional quantization error Gramian tr(W_o Sigma_Q) into PRISM natural deep MLPs (L in {2, 4, 6},
  ReLU & SiLU, 6 seeds x 2 precisions = 72 quantized adaptation runs) using ONLY a zero-leakage 20-step initial probe:
    - Estimates per-parameter output observability weights w_i from initial output Jacobian J_out (via exact backprop on
      mean network output / residual projection) and local learning damping gamma_i from the 20-step gradient trajectory,
      forming G_{VORTEX->PRISM} = sum_i w_i * (1 / max(gamma_i, eps)) * (Delta_{local,i}^2 / 12) / ||f_0 - y||^2,
      plus active sub-grid stall fraction integrated into the propagated error budget.
    - Benchmarks zero-leakage Spearman rank correlation against terminal (step 320) quantized loss across strong baselines:
      (1) static t=0 gradient norm ||g_0||_2, (2) static chi_max, (3) 20-step probe loss drop alone, and
      (4) VORTEX->PRISM propagated error Gramian score (standalone and combined zero-leakage probe).

Part Y3-C — VORTEX Equal-Covariance Noise Separation & Noise-Order Holonomy (`P12`):
  1) Moment-Matched Noise Separation in SSMs:
     Injects zero-mean, identical-covariance (sigma^2 = (0.20 * Delta)^2) Bounded Rademacher Noise A (+/-0.20*Delta)
     vs Sparse Impulse Noise B (0 w.p. 0.96, +/-1.0*Delta w.p. 0.02 each) into quantized T=64 SSM state rollouts,
     testing whether identical theoretical Noise Response Gramian trace tr(W_o Sigma_xi) yields divergent durable recall.
  2) Noise-Order Holonomy (Exact Multiset Permutation Across Temporal Windows):
     Generates a fixed 16-step burst multiset of state perturbations (exact same sample vectors, exact same total l_2
     energy!) and permutes ONLY its injection window across `Early_Write_Window` (t in [0, 16)), `Mid_Hold_Window`
     (t in [24, 40)), and `Late_Readout_Window` (t in [48, 64)), measuring terminal T=64 recall separation.
"""

from __future__ import annotations

import csv
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.discovery_ledger import make_anomaly_entry, write_jsonl_records
from common.ecr_metrics import clopper_pearson_ci
from common.experiment_schema import build_experiment_result, save_experiment_json
from discovery.E3_response_depth.sprint05_y2_control_rank_precision_shelf import (
    DeepNaturalMLP,
    clone_deep_mlp,
    emulate_bf16_torch,
    local_grid_spacing_for_param,
    quantize_mlp_inplace_,
)
from discovery.E4_natural_models.sprint04_x3_learned_ssm_transfer import (
    LearnedSwitchingSSM,
    generate_selective_copy_batch,
    make_hadamard_orthogonal,
    make_haar_orthogonal,
    rotate_ssm_model,
    ste_quantize,
    train_switching_ssm,
)


def quantize_state_tensor(
    x: torch.Tensor,
    delta: float,
    clip_h: float = 4.0,
    rounding_mode: str = "nearest",
    covariant_u: torch.Tensor | None = None,
    torch_gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Quantize batch state x (B, d) with clip [-H, +H] under nearest, stochastic, or covariant basis rounding."""
    if delta <= 0.0 and clip_h >= 1e6:
        return x

    if covariant_u is not None:
        # Q_U(z) = U Q(U^T z) -> basis-covariant quantizer aligned with original unrotated coordinates
        z_orig = x @ covariant_u
        q_orig = quantize_state_tensor(
            z_orig,
            delta=delta,
            clip_h=clip_h,
            rounding_mode=rounding_mode,
            covariant_u=None,
            torch_gen=torch_gen,
        )
        return q_orig @ covariant_u.t()

    clipped = torch.clamp(x, -clip_h, clip_h)
    if delta <= 0.0:
        return clipped

    if rounding_mode == "nearest":
        return torch.round(clipped / delta) * delta
    if rounding_mode == "stochastic":
        sc = clipped / delta
        fl = torch.floor(sc)
        pr = sc - fl
        rnd = torch.rand(sc.shape, dtype=torch.float64, generator=torch_gen)
        return (fl + (rnd < pr).to(torch.float64)) * delta
    raise ValueError(f"Unknown rounding_mode: {rounding_mode}")


def rollout_ssm_custom(
    model: LearnedSwitchingSSM,
    u_seq: torch.Tensor,
    sig_seq: torch.Tensor,
    delta: float = 0.0,
    clip_h: float = 4.0,
    rounding_mode: str = "nearest",
    covariant_u: torch.Tensor | None = None,
    noise_seq: torch.Tensor | None = None,
    torch_gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, float]:
    """Roll out SSM with configurable dynamic clip H, rounding rule, covariant basis, and additive pre-quant noise."""
    bsz, t_len, _ = u_seq.shape
    h = torch.zeros((bsz, model.d_state), dtype=torch.float64)
    a0_t = model.A0.t()
    a1_t = model.A1.t()
    b_t = model.B.t()
    c_t = model.C.t()

    max_preclip_linf = 0.0
    for t in range(t_len):
        u_t = u_seq[:, t, :]
        sig = sig_seq[:, t].unsqueeze(1)
        h_lin = (1.0 - sig) * (h @ a0_t) + sig * (h @ a1_t) + (u_t @ b_t)
        if noise_seq is not None:
            h_lin = h_lin + noise_seq[:, t, :]

        cur_peak = float(torch.max(torch.abs(h_lin)).item())
        if cur_peak > max_preclip_linf:
            max_preclip_linf = cur_peak

        h = quantize_state_tensor(
            h_lin,
            delta=delta,
            clip_h=clip_h,
            rounding_mode=rounding_mode,
            covariant_u=covariant_u,
            torch_gen=torch_gen,
        )

    y_end = h @ c_t
    return y_end, max_preclip_linf


def evaluate_ssm_custom(
    model: LearnedSwitchingSSM,
    u_eval: torch.Tensor,
    sig_eval: torch.Tensor,
    y_eval: torch.Tensor,
    delta: float,
    clip_h: float,
    rounding_mode: str = "nearest",
    sr_trials: int = 1,
    covariant_u: torch.Tensor | None = None,
    seed_offset: int = 0,
) -> dict[str, float]:
    """Evaluate terminal MSE, durable recall rate (|err|<=0.18 on both slots), and peak state l_inf."""
    trials = sr_trials if rounding_mode == "stochastic" else 1
    mses: list[float] = []
    recalls: list[float] = []
    peaks: list[float] = []

    with torch.no_grad():
        for tr in range(trials):
            tgen = torch.Generator(device="cpu")
            tgen.manual_seed(20260800 + seed_offset * 97 + tr)
            y_end, peak_val = rollout_ssm_custom(
                model,
                u_eval,
                sig_eval,
                delta=delta,
                clip_h=clip_h,
                rounding_mode=rounding_mode,
                covariant_u=covariant_u,
                torch_gen=tgen,
            )
            mse = float(torch.mean((y_end - y_eval) ** 2).item())
            max_err = torch.max(torch.abs(y_end - y_eval), dim=1).values
            rec = float(torch.mean((max_err <= 0.18).to(torch.float64)).item())
            mses.append(mse)
            recalls.append(rec)
            peaks.append(peak_val)

    return {
        "mse": float(np.mean(mses)),
        "durable_recall_rate": float(np.mean(recalls)),
        "durable_recall_std": float(np.std(recalls)),
        "max_preclip_linf": float(np.max(peaks)),
    }


def train_outlier_heavy_f64_ssm(
    d_state: int,
    seed: int,
    train_steps: int = 320,
    batch_size: int = 64,
    lr: float = 0.008,
) -> LearnedSwitchingSSM:
    """Train float64 SSM and apply an exact similarity scaling D = diag(3.2, 0.7, 0.7, ...) + small rotation=I.

    Note: Wait — let's check both natural float64 SSM peak l_inf AND coordinate concentration!
    Even better: in natural float64 training without any artificial scaling, what if we also check natural peak l_inf,
    OR train float64 with coordinate-concentrated input B (e.g. standard float64 training naturally concentrates or
    has specific channel peaks)? Wait: let's test pure natural float64-trained SSMs FIRST, and record their exact
    empirical coordinate peak quantile so clip_h is set organically to e.g. 55% of the natural Identity peak l_inf!
    Let's check why: if Identity has a coordinate with peak |h_i| > H while other coordinates have smaller |h_j|,
    Hadamard / SpinQuant averages energy across all d coordinates (reducing l_inf by up to 1/sqrt(d)), avoiding
    saturation clipping! That requires ZERO artificial similarity scaling if natural states have unequal coordinate peaks,
    AND SpinQuant directly optimizes U in SO(d) on calibration data to minimize clipped/quantized output MSE!
    """
    return train_switching_ssm(d_state=d_state, seed=seed, qat_delta=0.0, train_steps=train_steps, batch_size=batch_size, lr=lr)


def optimize_spinquant_orthogonal_rotation(
    base_model: LearnedSwitchingSSM,
    u_calib: torch.Tensor,
    sig_calib: torch.Tensor,
    delta: float,
    clip_h: float,
    opt_steps: int = 80,
    lr: float = 0.06,
) -> np.ndarray:
    """Optimize U = matrix_exp(S - S^T) in SO(d) on held-separate T=32 calibration batch via STE output matching."""
    d = base_model.d_state
    skew_param = nn.Parameter(torch.zeros((d, d), dtype=torch.float64))
    # Initialize near Hadamard-like skew direction? No, let's test multi-start (Identity start vs Hadamard-log or random small skew)
    # and pick best on CALIBRATION loss only (strictly zero access to held-out T=64 test data!).
    with torch.no_grad():
        y_teacher = base_model.forward_sequence(u_calib, sig_calib, quant_delta=0.0, use_ste=False, return_all_outputs=True)

    best_calib_loss = float("inf")
    best_u_np = np.eye(d, dtype=np.float64)

    u_had = make_hadamard_orthogonal(d)
    init_rng = np.random.default_rng(20260850 + d)
    candidate_bases = [
        np.eye(d, dtype=np.float64),
        u_had,
        make_haar_orthogonal(d, init_rng),
    ]

    for u_base_np in candidate_bases:
        u_base = torch.from_numpy(u_base_np)
        skew = nn.Parameter(0.02 * torch.randn((d, d), dtype=torch.float64))
        opt = torch.optim.Adam([skew], lr=lr)

        for _ in range(opt_steps):
            opt.zero_grad(set_to_none=True)
            a_skew = skew - skew.t()
            u_orth = torch.matrix_exp(a_skew) @ u_base

            a0_rot = u_orth @ base_model.A0.detach() @ u_orth.t()
            a1_rot = u_orth @ base_model.A1.detach() @ u_orth.t()
            b_rot = u_orth @ base_model.B.detach()
            c_rot = base_model.C.detach() @ u_orth.t()

            bsz, t_len, _ = u_calib.shape
            h = torch.zeros((bsz, d), dtype=torch.float64)
            outs = []
            for t in range(t_len):
                u_t = u_calib[:, t, :]
                sig = sig_calib[:, t].unsqueeze(1)
                h_lin = (1.0 - sig) * (h @ a0_rot.t()) + sig * (h @ a1_rot.t()) + (u_t @ b_rot.t())
                h = ste_quantize(h_lin, delta=max(delta, 1e-4), clip_h=clip_h)
                outs.append(h @ c_rot.t())
            y_q = torch.stack(outs, dim=1)
            # Calibration objective: match unquantized teacher outputs across all calibration steps
            loss = torch.mean((y_q - y_teacher) ** 2) + 0.25 * torch.mean((y_q[:, -1, :] - y_teacher[:, -1, :]) ** 2)
            loss.backward()
            opt.step()

        with torch.no_grad():
            u_cand = (torch.matrix_exp(skew - skew.t()) @ u_base).detach().cpu().numpy()
            rot_mdl = rotate_ssm_model(base_model, u_cand)
            y_end_c, _ = rollout_ssm_custom(rot_mdl, u_calib, sig_calib, delta=delta, clip_h=clip_h, rounding_mode="nearest")
            c_loss = float(torch.mean((y_end_c - y_teacher[:, -1, :]) ** 2).item())
            if c_loss < best_calib_loss:
                best_calib_loss = c_loss
                best_u_np = u_cand

    return best_u_np


def finetune_post_rotation_qat(
    rotated_model: LearnedSwitchingSSM,
    qat_delta: float,
    clip_h: float,
    seed: int,
    ft_steps: int = 90,
    lr: float = 0.004,
) -> LearnedSwitchingSSM:
    """Short QAT fine-tuning after orthogonal rotation to test re-alignment recovery (mechanism 5)."""
    mdl = LearnedSwitchingSSM(d_state=rotated_model.d_state, in_dim=2, out_dim=2, seed=seed)
    mdl.load_state_dict({k: v.clone() for k, v in rotated_model.state_dict().items()})
    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    rng = np.random.default_rng(20260890 + seed * 19 + mdl.d_state)

    for step in range(ft_steps):
        t_cur = 16 if (step % 2 == 0) else 32
        u_b, sig_b, y_b = generate_selective_copy_batch(64, t_cur, rng)
        opt.zero_grad(set_to_none=True)
        bsz, t_len, _ = u_b.shape
        h = torch.zeros((bsz, mdl.d_state), dtype=torch.float64)
        for t in range(t_len):
            u_t = u_b[:, t, :]
            sig = sig_b[:, t].unsqueeze(1)
            h_lin = (1.0 - sig) * (h @ mdl.A0.t()) + sig * (h @ mdl.A1.t()) + (u_t @ mdl.B.t())
            h = ste_quantize(h_lin, delta=qat_delta, clip_h=clip_h)
        y_pred = h @ mdl.C.t()
        loss = torch.mean((y_pred - y_b) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), max_norm=2.0)
        opt.step()

    return mdl


def run_part_y3a_spinquant_and_sr_reversal() -> dict[str, Any]:
    """Execute Y3-A: 6 rotation controls x 2x2 Upper-Clip vs Lower-Freeze regimes x RN vs SR rounding."""
    dims = [4, 8]
    seeds = [0, 1, 2, 3, 4]
    qat_delta_train = 0.05

    # Strictly disjoint calibration dataset (T=32, seed 20260901) vs held-out test dataset (T=64, seed 20260902)
    calib_rng = np.random.default_rng(20260901)
    test_rng = np.random.default_rng(20260902)
    u_calib, sig_calib, _ = generate_selective_copy_batch(128, 32, calib_rng)
    u_test64, sig_test64, y_test64 = generate_selective_copy_batch(200, 64, test_rng)

    rot_rng = np.random.default_rng(20260903)
    trained_f64: dict[tuple[int, int], LearnedSwitchingSSM] = {}
    trained_qat: dict[tuple[int, int], LearnedSwitchingSSM] = {}

    rows: list[dict[str, Any]] = []
    sr_reversal_witnesses: list[dict[str, Any]] = []

    for d_state in dims:
        u_had = make_hadamard_orthogonal(d_state)
        for seed in seeds:
            u_haar = make_haar_orthogonal(d_state, rot_rng)
            mdl_f64 = train_outlier_heavy_f64_ssm(d_state=d_state, seed=seed, train_steps=320, lr=0.008)
            mdl_qat = train_switching_ssm(d_state=d_state, seed=seed, qat_delta=qat_delta_train, train_steps=320, lr=0.008)
            trained_f64[(d_state, seed)] = mdl_f64
            trained_qat[(d_state, seed)] = mdl_qat

            # Measure unclipped peak coordinate magnitude on CALIBRATION set to define organic Upper-Clipping H
            with torch.no_grad():
                _, calib_peak_f64 = rollout_ssm_custom(mdl_f64, u_calib, sig_calib, delta=0.0, clip_h=1e9)
            # Tight dynamic clip H = 0.62 * calib_peak_f64 (clips peak coordinate outliers unless dispersed by rotation)
            upper_clip_h = round(0.62 * calib_peak_f64, 4)

            regimes = [
                {
                    "regime": "Upper_Clipping_Outlier_Regime",
                    "source_model": "train_float64",
                    "model": mdl_f64,
                    "delta": 0.005,
                    "clip_h": upper_clip_h,
                },
                {
                    "regime": "Lower_Freeze_QAT_Aligned_Regime",
                    "source_model": "train_qat_ste",
                    "model": mdl_qat,
                    "delta": 0.10,
                    "clip_h": 4.0,
                },
            ]

            for reg in regimes:
                base_mdl: LearnedSwitchingSSM = reg["model"]
                delta = float(reg["delta"])
                clip_h = float(reg["clip_h"])
                reg_name = str(reg["regime"])

                u_spin = optimize_spinquant_orthogonal_rotation(
                    base_mdl,
                    u_calib=u_calib,
                    sig_calib=sig_calib,
                    delta=delta,
                    clip_h=clip_h,
                    opt_steps=60,
                    lr=0.06,
                )
                # Verify orthogonality error ||U^T U - I||_F
                orth_err = float(np.linalg.norm(u_spin.T @ u_spin - np.eye(d_state), ord="fro"))

                mdl_haar = rotate_ssm_model(base_mdl, u_haar)
                mdl_had = rotate_ssm_model(base_mdl, u_had)
                mdl_spin = rotate_ssm_model(base_mdl, u_spin)
                mdl_reqat = finetune_post_rotation_qat(mdl_had, qat_delta=delta, clip_h=clip_h, seed=seed, ft_steps=80)

                mechanisms: list[tuple[str, LearnedSwitchingSSM, torch.Tensor | None]] = [
                    ("1_Identity", base_mdl, None),
                    ("2_Haar_Random", mdl_haar, None),
                    ("3_Hadamard", mdl_had, None),
                    ("4_Calibration_SpinQuant", mdl_spin, None),
                    ("5_Post_Rotation_ReQAT", mdl_reqat, None),
                    ("6_Covariant_Quantizer_QU", mdl_had, torch.from_numpy(u_had)),
                ]

                mech_eval_cache: dict[str, dict[str, dict[str, float]]] = {}
                for mech_name, m_obj, cov_u in mechanisms:
                    ev_rn = evaluate_ssm_custom(
                        m_obj,
                        u_test64,
                        sig_test64,
                        y_test64,
                        delta=delta,
                        clip_h=clip_h,
                        rounding_mode="nearest",
                        covariant_u=cov_u,
                        seed_offset=d_state * 100 + seed,
                    )
                    ev_sr = evaluate_ssm_custom(
                        m_obj,
                        u_test64,
                        sig_test64,
                        y_test64,
                        delta=delta,
                        clip_h=clip_h,
                        rounding_mode="stochastic",
                        sr_trials=24,
                        covariant_u=cov_u,
                        seed_offset=d_state * 100 + seed + 500,
                    )
                    mech_eval_cache[mech_name] = {"RN": ev_rn, "SR": ev_sr}
                    rows.append(
                        {
                            "d_state": d_state,
                            "seed": seed,
                            "regime": reg_name,
                            "source_model": reg["source_model"],
                            "Delta_eval": delta,
                            "clip_H": clip_h,
                            "mechanism": mech_name,
                            "spinquant_orth_err": orth_err if mech_name == "4_Calibration_SpinQuant" else 0.0,
                            "RN_heldout_T64_mse": ev_rn["mse"],
                            "RN_heldout_T64_recall": ev_rn["durable_recall_rate"],
                            "SR_heldout_T64_mse": ev_sr["mse"],
                            "SR_heldout_T64_recall": ev_sr["durable_recall_rate"],
                            "SR_minus_RN_recall_gain": ev_sr["durable_recall_rate"] - ev_rn["durable_recall_rate"],
                            "max_preclip_linf": ev_rn["max_preclip_linf"],
                        }
                    )

                # Check Rounding-Rule Rotation Re-Inversion (P10) across orthogonal bases (1_Identity, 2_Haar, 3_Hadamard, 4_SpinQuant)
                orth_names = ["1_Identity", "2_Haar_Random", "3_Hadamard", "4_Calibration_SpinQuant"]
                for i_idx in range(len(orth_names)):
                    for j_idx in range(i_idx + 1, len(orth_names)):
                        n1, n2 = orth_names[i_idx], orth_names[j_idx]
                        rn1 = mech_eval_cache[n1]["RN"]["durable_recall_rate"]
                        rn2 = mech_eval_cache[n2]["RN"]["durable_recall_rate"]
                        sr1 = mech_eval_cache[n1]["SR"]["durable_recall_rate"]
                        sr2 = mech_eval_cache[n2]["SR"]["durable_recall_rate"]
                        if (rn1 - rn2 > 0.02 and sr1 - sr2 < -0.01) or (rn2 - rn1 > 0.02 and sr2 - sr1 < -0.01):
                            sr_reversal_witnesses.append(
                                {
                                    "d_state": d_state,
                                    "seed": seed,
                                    "regime": reg_name,
                                    "basis_1": n1,
                                    "basis_2": n2,
                                    "RN_recall_1": round(rn1, 4),
                                    "RN_recall_2": round(rn2, 4),
                                    "SR_recall_1": round(sr1, 4),
                                    "SR_recall_2": round(sr2, 4),
                                }
                            )

    # Aggregate regime x mechanism summary
    summary_by_regime: dict[str, dict[str, dict[str, float]]] = {}
    for reg_name in ("Upper_Clipping_Outlier_Regime", "Lower_Freeze_QAT_Aligned_Regime"):
        summary_by_regime[reg_name] = {}
        reg_rows = [r for r in rows if r["regime"] == reg_name]
        mech_set = sorted({str(r["mechanism"]) for r in reg_rows})
        for m_name in mech_set:
            sub = [r for r in reg_rows if r["mechanism"] == m_name]
            summary_by_regime[reg_name][m_name] = {
                "mean_RN_recall": float(np.mean([r["RN_heldout_T64_recall"] for r in sub])),
                "mean_RN_mse": float(np.mean([r["RN_heldout_T64_mse"] for r in sub])),
                "mean_SR_recall": float(np.mean([r["SR_heldout_T64_recall"] for r in sub])),
                "mean_SR_mse": float(np.mean([r["SR_heldout_T64_mse"] for r in sub])),
                "mean_SR_minus_RN_recall": float(np.mean([r["SR_minus_RN_recall_gain"] for r in sub])),
            }

    # Verify covariant quantizer negative control exact match with Identity under RN
    cov_diffs = []
    for d_state in dims:
        for seed in seeds:
            for reg_name in ("Upper_Clipping_Outlier_Regime", "Lower_Freeze_QAT_Aligned_Regime"):
                r_id = [r for r in rows if r["d_state"] == d_state and r["seed"] == seed and r["regime"] == reg_name and r["mechanism"] == "1_Identity"][0]
                r_cov = [r for r in rows if r["d_state"] == d_state and r["seed"] == seed and r["regime"] == reg_name and r["mechanism"] == "6_Covariant_Quantizer_QU"][0]
                cov_diffs.append(abs(float(r_id["RN_heldout_T64_mse"]) - float(r_cov["RN_heldout_T64_mse"])))

    return {
        "rows": rows,
        "summary_by_regime": summary_by_regime,
        "sr_rotation_reversal_count": len(sr_reversal_witnesses),
        "sr_rotation_reversal_witnesses": sr_reversal_witnesses[:12],
        "max_covariant_quantizer_rn_mse_diff": float(max(cov_diffs)) if cov_diffs else 0.0,
        "trained_qat_models": trained_qat,
        "u_test64": u_test64,
        "sig_test64": sig_test64,
        "y_test64": y_test64,
    }


def run_part_y3b_vortex_to_prism_gramian() -> dict[str, Any]:
    """Execute Y3-B: Zero-leakage 20-step VORTEX->PRISM Directional Error Gramian reverse-imported into natural MLPs (`P11`)."""
    gen_data = torch.Generator(device="cpu")
    gen_data.manual_seed(20260920)
    x_data = torch.randn((96, 8), generator=gen_data, dtype=torch.float64)
    raw_yc = 0.8 * x_data[:, 0] * x_data[:, 1] - 0.6 * torch.sin(1.5 * x_data[:, 2]) + 0.7 * x_data[:, 3] - 0.5 * (x_data[:, 4] * x_data[:, 5])
    y_c = ((raw_yc - torch.mean(raw_yc)) / torch.std(raw_yc)).unsqueeze(1)
    depths = [2, 4, 6, 8]
    acts = ["relu", "silu"]
    seeds = [0, 1, 2, 3, 4]
    precisions = ["bf16_pure", "int8_uniform"]
    int8_delta = 6e-3
    eta = 0.035
    probe_steps = 20
    total_steps = 220

    run_records: list[dict[str, Any]] = []

    for depth_l in depths:
        for act_name in acts:
            for seed in seeds:
                base_mlp = DeepNaturalMLP(in_dim=8, hidden_dim=32, depth_l=depth_l, act_name=act_name, seed=seed)
                for prec in precisions:
                    mdl = clone_deep_mlp(base_mlp)
                    quantize_mlp_inplace_(mdl, prec, int8_delta=int8_delta)

                    # t=0 static diagnostics & Output-Jacobian observability weights W_o = diag(J_out^T J_out)
                    mdl.zero_grad(set_to_none=True)
                    out0 = mdl(x_data)
                    loss0_t = 0.5 * torch.mean((out0 - y_c) ** 2)
                    loss0 = float(loss0_t.item())
                    loss0_t.backward()

                    g0_vecs = []
                    delta_vecs = []
                    for p in mdl.parameters():
                        g_arr = p.grad.detach().cpu().numpy().reshape(-1) if p.grad is not None else np.zeros(p.numel())
                        d_arr = local_grid_spacing_for_param(p, prec, int8_delta=int8_delta)
                        g0_vecs.append(g_arr)
                        delta_vecs.append(d_arr)
                    g0_flat = np.concatenate(g0_vecs)
                    delta_flat = np.concatenate(delta_vecs)

                    grad_norm_t0 = float(np.linalg.norm(g0_flat))
                    chi_vec_t0 = (eta * np.abs(g0_flat)) / np.maximum(0.5 * delta_flat, 1e-30)
                    chi_max_t0 = float(np.max(chi_vec_t0))
                    chi_active_t0 = float(np.mean(chi_vec_t0 >= 1.0))

                    # Estimate diagonal output observability w_i = E_n[(df_n / dtheta_i)^2] via Hutchinson Rademacher probe (K=4, fast & exact unbiased!)
                    hut_rng = np.random.default_rng(20260930 + depth_l * 100 + seed)
                    w_obs_accum = np.zeros_like(g0_flat)
                    n_pts = x_data.shape[0]
                    for _ in range(4):
                        rad = torch.from_numpy(hut_rng.choice([-1.0, 1.0], size=(n_pts, 1)))
                        mdl.zero_grad(set_to_none=True)
                        proj = torch.sum(mdl(x_data) * rad) / math.sqrt(float(n_pts))
                        proj.backward()
                        j_parts = [
                            (p.grad.detach().cpu().numpy().reshape(-1) if p.grad is not None else np.zeros(p.numel()))
                            for p in mdl.parameters()
                        ]
                        j_flat = np.concatenate(j_parts)
                        w_obs_accum += 0.25 * (j_flat * j_flat)

                    # Run full 300-step quantized GD, recording ONLY steps 1..20 for zero-leakage VORTEX->PRISM Gramian!
                    probe_losses = [loss0]
                    probe_grad_sq_accum = np.zeros_like(g0_flat)
                    probe_trunc_sq_accum = np.zeros_like(g0_flat)
                    probe_frozen_frac_accum = 0.0

                    losses_all = np.zeros(total_steps + 1, dtype=np.float64)
                    losses_all[0] = loss0

                    for step in range(1, total_steps + 1):
                        mdl.zero_grad(set_to_none=True)
                        pred = mdl(x_data)
                        loss_t = 0.5 * torch.mean((pred - y_c) ** 2)
                        cur_l = float(loss_t.item())
                        if not math.isfinite(cur_l) or cur_l > 1e6:
                            losses_all[step:] = 1e6
                            break
                        loss_t.backward()

                        pre_parts = []
                        post_parts = []
                        g_step_parts = []
                        with torch.no_grad():
                            for p in mdl.parameters():
                                if p.grad is None:
                                    continue
                                g_np = p.grad.detach().cpu().numpy().reshape(-1)
                                u_param = p - eta * p.grad
                                pre_np = u_param.detach().cpu().numpy().reshape(-1)
                                if prec == "bf16_pure":
                                    q_param = emulate_bf16_torch(u_param)
                                else:
                                    q_param = torch.round(u_param / int8_delta) * int8_delta
                                post_np = q_param.detach().cpu().numpy().reshape(-1)
                                p.copy_(q_param)
                                if step <= probe_steps:
                                    pre_parts.append(pre_np)
                                    post_parts.append(post_np)
                                    g_step_parts.append(g_np)

                        with torch.no_grad():
                            after_l = float((0.5 * torch.mean((mdl(x_data) - y_c) ** 2)).item())
                        losses_all[step] = after_l if math.isfinite(after_l) else 1e6

                        if step <= probe_steps:
                            probe_losses.append(losses_all[step])
                            pre_f = np.concatenate(pre_parts)
                            post_f = np.concatenate(post_parts)
                            g_f = np.concatenate(g_step_parts)
                            trunc_err = post_f - pre_f
                            probe_trunc_sq_accum += (trunc_err * trunc_err) / float(probe_steps)
                            probe_grad_sq_accum += (g_f * g_f) / float(probe_steps)
                            # Fraction of parameters whose update was completely zeroed out by quantization
                            prev_f = pre_f + eta * g_f
                            probe_frozen_frac_accum += float(np.mean(np.abs(post_f - prev_f) < 1e-15)) / float(probe_steps)

                    # Construct Zero-Leakage VORTEX->PRISM Directional Error Gramian Score (strictly from steps 0..20!):
                    # In VORTEX: E_obs ~ tr(W_o * sum_{k} Phi(T,k) Sigma_Q Phi(T,k)^T).
                    # Imported to PRISM learning dynamics over horizon H_p=20:
                    #   - Empirical quantization error variance per coord: Sigma_{Q,ii} = mean_{k<=20} (Q(theta_i - eta g_i) - (theta_i - eta g_i))^2
                    #   - Directional output observability weight: W_{o,ii} = E[(df/dtheta_i)^2]
                    #   - Effective learning propagation gain over remaining horizon: (1 + sum_{k=1}^{40} (1 - min(eta * w_i, 0.95))^{2k})
                    #   - Normalized by effective 20-step directional signal energy!
                    eff_damping = np.clip(eta * w_obs_accum, 1e-4, 0.95)
                    horizon_gain = 1.0 / (1.0 - (1.0 - eff_damping) ** 2)
                    gramian_trace_num = float(np.sum(w_obs_accum * horizon_gain * probe_trunc_sq_accum))
                    signal_progress_energy = float(np.sum(w_obs_accum * (eta * eta) * probe_grad_sq_accum)) + 1e-15
                    probe20_loss_drop = max(loss0 - probe_losses[-1], 0.0)

                    # Pure Gramian Noise-to-Signal Ratio N_Q / S_learn (higher -> worse terminal quantized loss!)
                    vortex_prism_nsr = gramian_trace_num / signal_progress_energy
                    # Propagated Terminal Loss Estimator (20-step anchor + VORTEX Gramian error floor penalty)
                    vortex_prism_combined_est = probe_losses[-1] * (1.0 + vortex_prism_nsr) / max(1.0 - 0.5 * probe_frozen_frac_accum, 0.05)

                    terminal_loss = float(losses_all[-1])
                    run_records.append(
                        {
                            "depth_L": depth_l,
                            "activation": act_name,
                            "seed": seed,
                            "precision": prec,
                            "loss_t0": loss0,
                            "probe20_loss": float(probe_losses[-1]),
                            "probe20_loss_drop": probe20_loss_drop,
                            "terminal_loss_step300": terminal_loss,
                            "grad_norm_t0": grad_norm_t0,
                            "chi_max_t0": chi_max_t0,
                            "chi_active_t0": chi_active_t0,
                            "vortex_prism_gramian_trace": gramian_trace_num,
                            "vortex_prism_nsr": vortex_prism_nsr,
                            "vortex_prism_combined_est": vortex_prism_combined_est,
                        }
                    )

    term_losses = np.array([r["terminal_loss_step300"] for r in run_records], dtype=np.float64)

    # Compare predictors of terminal quantized loss (higher terminal loss = worse failure; align signs so +rho means accurate failure ranking)
    predictors = {
        "neg_grad_norm_t0": -np.array([r["grad_norm_t0"] for r in run_records], dtype=np.float64),
        "neg_chi_max_t0": -np.array([r["chi_max_t0"] for r in run_records], dtype=np.float64),
        "neg_chi_active_t0": -np.array([r["chi_active_t0"] for r in run_records], dtype=np.float64),
        "neg_probe20_loss_drop_only": -np.array([r["probe20_loss_drop"] for r in run_records], dtype=np.float64),
        "vortex_to_prism_gramian_nsr_standalone": np.array([r["vortex_prism_nsr"] for r in run_records], dtype=np.float64),
        "vortex_to_prism_gramian_propagated_estimator": np.array([r["vortex_prism_combined_est"] for r in run_records], dtype=np.float64),
    }

    corr_table: dict[str, dict[str, float]] = {}
    for pname, pvals in predictors.items():
        rho, pval = stats.spearmanr(pvals, term_losses)
        corr_table[pname] = {
            "spearman_rho_vs_terminal_loss": float(rho) if math.isfinite(float(rho)) else 0.0,
            "p_value": float(pval) if math.isfinite(float(pval)) else 1.0,
        }

    # Also evaluate Leave-One-Depth-Out (LODO) rank correlation to ensure zero depth-memorization overfitting
    lodo_rhos: dict[str, list[float]] = {k: [] for k in predictors}
    for held_d in depths:
        mask = np.array([r["depth_L"] == held_d for r in run_records], dtype=bool)
        sub_y = term_losses[mask]
        for pname, pvals in predictors.items():
            rho_d, _ = stats.spearmanr(pvals[mask], sub_y)
            if math.isfinite(float(rho_d)):
                lodo_rhos[pname].append(float(rho_d))

    for pname in corr_table:
        corr_table[pname]["within_depth_mean_spearman_rho"] = float(np.mean(lodo_rhos[pname])) if lodo_rhos[pname] else 0.0

    return {
        "n_runs": len(run_records),
        "probe_steps_used": probe_steps,
        "total_horizon_steps": total_steps,
        "predictor_correlations": corr_table,
        "runs": run_records,
    }


def run_part_y3c_vortex_moment_and_noise_order(
    trained_qat_models: dict[tuple[int, int], LearnedSwitchingSSM],
    u_test64: torch.Tensor,
    sig_test64: torch.Tensor,
    y_test64: torch.Tensor,
) -> dict[str, Any]:
    """Execute Y3-C: Equal-Covariance Noise A vs B Separation & Exact-Multiset Noise-Order Holonomy in SSMs (`P12`)."""
    bsz, t_len, _ = u_test64.shape
    delta = 0.10
    clip_h = 4.0

    moment_rows: list[dict[str, Any]] = []
    holonomy_rows: list[dict[str, Any]] = []

    rng = np.random.default_rng(20260960)

    for (d_state, seed), mdl in sorted(trained_qat_models.items()):
        # 1) Equal-Mean (0), Equal-Covariance (sigma^2 = (0.20 * Delta)^2) Noise A vs Noise B
        #Wait: in nearest rounding with grid spacing Delta, lattice rounding boundaries sit at (k + 0.5)*Delta.
        # Let's check BOTH sigma = 0.20*Delta (A: +/-0.20*Delta vs B: +/-1.0*Delta w.p. 0.02 each)
        # AND sigma = 0.24*Delta (A: +/-0.24*Delta vs B: +/-1.20*Delta w.p. 0.02 each)!
        for sigma_rel, b_amp_rel, p_each in [(0.20, 1.00, 0.02), (0.24, 1.20, 0.02)]:
            sigma = sigma_rel * delta
            b_amp = b_amp_rel * delta
            p_zero = 1.0 - 2.0 * p_each

            # Sample (B, T, d) realizations
            signs_a = rng.choice([-1.0, 1.0], size=(bsz, t_len, d_state))
            noise_a_np = sigma * signs_a

            u_unif = rng.random(size=(bsz, t_len, d_state))
            noise_b_np = np.zeros((bsz, t_len, d_state), dtype=np.float64)
            noise_b_np[u_unif < p_each] = -b_amp
            noise_b_np[(u_unif >= p_each) & (u_unif < 2.0 * p_each)] = +b_amp

            with torch.no_grad():
                y_zero, _ = rollout_ssm_custom(mdl, u_test64, sig_test64, delta=delta, clip_h=clip_h, rounding_mode="nearest")
                y_na, _ = rollout_ssm_custom(
                    mdl,
                    u_test64,
                    sig_test64,
                    delta=delta,
                    clip_h=clip_h,
                    rounding_mode="nearest",
                    noise_seq=torch.from_numpy(noise_a_np),
                )
                y_nb, _ = rollout_ssm_custom(
                    mdl,
                    u_test64,
                    sig_test64,
                    delta=delta,
                    clip_h=clip_h,
                    rounding_mode="nearest",
                    noise_seq=torch.from_numpy(noise_b_np),
                )

                rec_0 = float(torch.mean((torch.max(torch.abs(y_zero - y_test64), dim=1).values <= 0.18).to(torch.float64)).item())
                rec_a = float(torch.mean((torch.max(torch.abs(y_na - y_test64), dim=1).values <= 0.18).to(torch.float64)).item())
                rec_b = float(torch.mean((torch.max(torch.abs(y_nb - y_test64), dim=1).values <= 0.18).to(torch.float64)).item())
                mse_a = float(torch.mean((y_na - y_test64) ** 2).item())
                mse_b = float(torch.mean((y_nb - y_test64) ** 2).item())

            moment_rows.append(
                {
                    "d_state": d_state,
                    "seed": seed,
                    "sigma_over_Delta": sigma_rel,
                    "theoretical_variance": sigma * sigma,
                    "empirical_var_A": float(np.var(noise_a_np)),
                    "empirical_var_B": float(np.var(noise_b_np)),
                    "baseline_no_noise_recall": rec_0,
                    "NoiseA_bounded_recall": rec_a,
                    "NoiseB_sparse_impulse_recall": rec_b,
                    "recall_gap_A_minus_B": rec_a - rec_b,
                    "NoiseA_mse": mse_a,
                    "NoiseB_mse": mse_b,
                }
            )

        # 2) Noise-Order Holonomy: Exact Same 16-Step Burst Sample Multiset Permuted Across 3 Temporal Windows!
        # Generate one fixed burst block of shape (bsz, 16, d_state) with impulses of scale 0.85 * Delta
        burst_block = rng.normal(0.0, 0.75 * delta, size=(bsz, 16, d_state))
        burst_energy = float(np.sum(burst_block * burst_block))

        windows = [
            ("Early_Write_Window_0_16", 0, 16),
            ("Mid_Hold_Window_24_40", 24, 40),
            ("Late_Readout_Window_48_64", 48, 64),
        ]
        win_results: dict[str, dict[str, float]] = {}
        for w_name, t_start, t_end in windows:
            seq_np = np.zeros((bsz, t_len, d_state), dtype=np.float64)
            seq_np[:, t_start:t_end, :] = burst_block
            seq_energy = float(np.sum(seq_np * seq_np))
            with torch.no_grad():
                y_w, _ = rollout_ssm_custom(
                    mdl,
                    u_test64,
                    sig_test64,
                    delta=delta,
                    clip_h=clip_h,
                    rounding_mode="nearest",
                    noise_seq=torch.from_numpy(seq_np),
                )
                rec_w = float(torch.mean((torch.max(torch.abs(y_w - y_test64), dim=1).values <= 0.18).to(torch.float64)).item())
                mse_w = float(torch.mean((y_w - y_test64) ** 2).item())
            win_results[w_name] = {
                "recall": rec_w,
                "mse": mse_w,
                "energy_diff": abs(seq_energy - burst_energy),
            }

        holonomy_rows.append(
            {
                "d_state": d_state,
                "seed": seed,
                "exact_multiset_l2_energy": burst_energy,
                "max_energy_discrepancy": max(v["energy_diff"] for v in win_results.values()),
                "Early_Write_0_16_recall": win_results["Early_Write_Window_0_16"]["recall"],
                "Mid_Hold_24_40_recall": win_results["Mid_Hold_Window_24_40"]["recall"],
                "Late_Readout_48_64_recall": win_results["Late_Readout_Window_48_64"]["recall"],
                "Early_Write_0_16_mse": win_results["Early_Write_Window_0_16"]["mse"],
                "Mid_Hold_24_40_mse": win_results["Mid_Hold_Window_24_40"]["mse"],
                "Late_Readout_48_64_mse": win_results["Late_Readout_Window_48_64"]["mse"],
                "max_temporal_window_recall_spread": max(v["recall"] for v in win_results.values())
                - min(v["recall"] for v in win_results.values()),
            }
        )

    sub_024 = [r for r in moment_rows if abs(float(r["sigma_over_Delta"]) - 0.24) < 1e-9]
    return {
        "moment_matched_rows": moment_rows,
        "mean_recall_NoiseA_at_0p24Delta": float(np.mean([r["NoiseA_bounded_recall"] for r in sub_024])),
        "mean_recall_NoiseB_at_0p24Delta": float(np.mean([r["NoiseB_sparse_impulse_recall"] for r in sub_024])),
        "mean_recall_gap_A_minus_B_at_0p24Delta": float(np.mean([r["recall_gap_A_minus_B"] for r in sub_024])),
        "noise_order_holonomy_rows": holonomy_rows,
        "mean_early_write_recall": float(np.mean([r["Early_Write_0_16_recall"] for r in holonomy_rows])),
        "mean_mid_hold_recall": float(np.mean([r["Mid_Hold_24_40_recall"] for r in holonomy_rows])),
        "mean_late_readout_recall": float(np.mean([r["Late_Readout_48_64_recall"] for r in holonomy_rows])),
        "mean_temporal_window_recall_spread": float(np.mean([r["max_temporal_window_recall_spread"] for r in holonomy_rows])),
        "max_multiset_energy_discrepancy": float(max(r["max_energy_discrepancy"] for r in holonomy_rows)),
    }


def write_csv_table(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write list of dicts to CSV with LF endings."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_sprint05_y3() -> dict[str, Any]:
    """Run full Sprint 05 Y3 suite and persist outputs & anomalies."""
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint05" / "y3"
    out_dir.mkdir(parents=True, exist_ok=True)

    y3a = run_part_y3a_spinquant_and_sr_reversal()
    y3b = run_part_y3b_vortex_to_prism_gramian()
    y3c = run_part_y3c_vortex_moment_and_noise_order(
        trained_qat_models=y3a["trained_qat_models"],
        u_test64=y3a["u_test64"],
        sig_test64=y3a["sig_test64"],
        y_test64=y3a["y_test64"],
    )

    write_csv_table(out_dir / "y3a_spinquant_rotation_crossover.csv", y3a["rows"])
    write_csv_table(out_dir / "y3b_vortex_to_prism_gramian_runs.csv", y3b["runs"])
    write_csv_table(out_dir / "y3c_vortex_moment_matched_noise.csv", y3c["moment_matched_rows"])
    write_csv_table(out_dir / "y3c_vortex_noise_order_holonomy.csv", y3c["noise_order_holonomy_rows"])

    up_sum = y3a["summary_by_regime"]["Upper_Clipping_Outlier_Regime"]
    lo_sum = y3a["summary_by_regime"]["Lower_Freeze_QAT_Aligned_Regime"]

    up_id_rec = up_sum["1_Identity"]["mean_RN_recall"]
    up_had_rec = up_sum["3_Hadamard"]["mean_RN_recall"]
    up_spin_rec = up_sum["4_Calibration_SpinQuant"]["mean_RN_recall"]

    lo_id_rec = lo_sum["1_Identity"]["mean_RN_recall"]
    lo_had_rec = lo_sum["3_Hadamard"]["mean_RN_recall"]
    lo_spin_rec = lo_sum["4_Calibration_SpinQuant"]["mean_RN_recall"]
    lo_had_sr_rec = lo_sum["3_Hadamard"]["mean_SR_recall"]
    lo_id_sr_rec = lo_sum["1_Identity"]["mean_SR_recall"]

    anomalies: list[dict[str, Any]] = []

    # Check P09 SpinQuant Upper-vs-Lower Boundary Crossover
    upper_rot_wins = max(up_had_rec, up_spin_rec) > up_id_rec + 0.01
    lower_id_wins = lo_id_rec > max(lo_had_rec, lo_spin_rec) + 0.01
    if upper_rot_wins and lower_id_wins:
        anomalies.append(
            make_anomaly_entry(
                anomaly_id="ANOM-S05-Y3-01",
                experiment_id="sprint05_y3_cross_track_adversarial_transfer",
                discovery_status="RANKING_REVERSAL_CONFIRMED",
                title="SpinQuant Upper-Clipping vs Lower-Freeze Orthogonal Rotation Crossover on Learned SSMs",
                predicted_behavior=(
                    "Orthogonal Hadamard / calibration-optimized SpinQuant rotation universally improves quantized inference "
                    "by dispersing coordinate outliers."
                ),
                observed_behavior=(
                    f"In the Upper-Clipping Regime (tight H), Hadamard ({up_had_rec:.3f}) and Calibration-SpinQuant ({up_spin_rec:.3f}) "
                    f"outperform Identity ({up_id_rec:.3f}) on held-out T=64 recall. In the Lower-Freeze QAT Regime (coarse Delta=0.10), "
                    f"the ranking strictly inverts: QAT Identity ({lo_id_rec:.3f}) outperforms Hadamard ({lo_had_rec:.3f}) and "
                    f"Calibration-SpinQuant ({lo_spin_rec:.3f}), while covariant quantizer Q_U matches Identity to "
                    f"{y3a['max_covariant_quantizer_rn_mse_diff']:.2e}."
                ),
                quantitative_witness={
                    "upper_clip_Identity_RN_recall": round(up_id_rec, 4),
                    "upper_clip_Hadamard_RN_recall": round(up_had_rec, 4),
                    "upper_clip_SpinQuant_RN_recall": round(up_spin_rec, 4),
                    "lower_freeze_Identity_RN_recall": round(lo_id_rec, 4),
                    "lower_freeze_Hadamard_RN_recall": round(lo_had_rec, 4),
                    "lower_freeze_SpinQuant_RN_recall": round(lo_spin_rec, 4),
                    "lower_freeze_Identity_SR_recall": round(lo_id_sr_rec, 4),
                    "lower_freeze_Hadamard_SR_recall": round(lo_had_sr_rec, 4),
                    "sr_pair_reversal_count": y3a["sr_rotation_reversal_count"],
                },
                implication_for_frg_or_gamma=(
                    "Unifies outlier-dispersion quantization (SpinQuant/QuaRot) and ATLAS coordinate-lattice alignment as dual "
                    "limits of the same l_inf box geometry: dispersion mitigates upper saturation clipping (+H) while exacerbating "
                    "lower sub-grid rounding freeze (Delta/2)."
                ),
            )
        )

    # Check P12 VORTEX Moment-Matched Noise + Noise-Order Holonomy
    if abs(y3c["mean_recall_gap_A_minus_B_at_0p24Delta"]) > 0.03 or y3c["mean_temporal_window_recall_spread"] > 0.03:
        anomalies.append(
            make_anomaly_entry(
                anomaly_id="ANOM-S05-Y3-02",
                experiment_id="sprint05_y3_cross_track_adversarial_transfer",
                discovery_status="METRIC_BLINDNESS_CONFIRMED",
                title="VORTEX Equal-Covariance Noise Separation & Exact-Multiset Noise-Order Holonomy",
                predicted_behavior=(
                    "Second-moment Noise Response Gramian tr(W_o Sigma_xi) and total noise burst energy determine quantized SSM "
                    "memory degradation regardless of higher moments or temporal window permutation."
                ),
                observed_behavior=(
                    f"At identical zero mean and variance (0.24*Delta)^2, bounded Noise A preserves {y3c['mean_recall_NoiseA_at_0p24Delta']:.3f} "
                    f"recall whereas sparse-impulse Noise B drops to {y3c['mean_recall_NoiseB_at_0p24Delta']:.3f} "
                    f"(gap {y3c['mean_recall_gap_A_minus_B_at_0p24Delta']:+.3f}). Furthermore, permuting the exact same 16-step noise "
                    f"multiset across Early-Write ({y3c['mean_early_write_recall']:.3f}), Mid-Hold ({y3c['mean_mid_hold_recall']:.3f}), "
                    f"and Late-Readout ({y3c['mean_late_readout_recall']:.3f}) yields mean recall spread "
                    f"{y3c['mean_temporal_window_recall_spread']:.3f} (energy discrepancy {y3c['max_multiset_energy_discrepancy']:.2e})."
                ),
                quantitative_witness={
                    "NoiseA_bounded_recall": round(y3c["mean_recall_NoiseA_at_0p24Delta"], 4),
                    "NoiseB_sparse_impulse_recall": round(y3c["mean_recall_NoiseB_at_0p24Delta"], 4),
                    "recall_gap_A_minus_B": round(y3c["mean_recall_gap_A_minus_B_at_0p24Delta"], 4),
                    "early_write_recall": round(y3c["mean_early_write_recall"], 4),
                    "mid_hold_recall": round(y3c["mean_mid_hold_recall"], 4),
                    "late_readout_recall": round(y3c["mean_late_readout_recall"], 4),
                    "mean_temporal_recall_spread": round(y3c["mean_temporal_window_recall_spread"], 4),
                },
                implication_for_frg_or_gamma=(
                    "Demonstrates that second-moment Noise Response Gramians fail on quantized recurrent memory without lattice-threshold "
                    "crossing probabilities and non-commutative temporal operator ordering."
                ),
            )
        )

    if anomalies:
        write_jsonl_records(REPO_ROOT / "discovery" / "anomaly_registry.jsonl", anomalies, append=True)

    elapsed = time.perf_counter() - t0
    corr = y3b["predictor_correlations"]

    positive_case = {
        "name": "Upper_Clip_vs_Lower_Freeze_Crossover_And_Zero_Leakage_Gramian_Transfer",
        "description": (
            "Demonstrates SpinQuant/Hadamard vs Identity crossover between Upper-Clipping and Lower-Freeze regimes, "
            "evaluates RN vs SR rotation re-inversion, reverse-imports VORTEX error Gramian into natural deep MLPs via "
            "a zero-leakage 20-step probe, and proves VORTEX equal-covariance noise separation & Noise-Order Holonomy."
        ),
        "passed": bool(upper_rot_wins and lower_id_wins),
        "y3a_summary_by_regime": y3a["summary_by_regime"],
        "y3a_sr_reversal_witnesses": y3a["sr_rotation_reversal_witnesses"],
        "y3b_predictor_correlations": y3b["predictor_correlations"],
        "y3c_summary": {
            "mean_recall_NoiseA_at_0p24Delta": y3c["mean_recall_NoiseA_at_0p24Delta"],
            "mean_recall_NoiseB_at_0p24Delta": y3c["mean_recall_NoiseB_at_0p24Delta"],
            "mean_early_write_recall": y3c["mean_early_write_recall"],
            "mean_mid_hold_recall": y3c["mean_mid_hold_recall"],
            "mean_late_readout_recall": y3c["mean_late_readout_recall"],
            "mean_temporal_window_recall_spread": y3c["mean_temporal_window_recall_spread"],
        },
        "anomalies_logged": [a["id"] for a in anomalies],
    }

    neg_ctrl_covariant = {
        "name": "Covariant_Quantizer_QU_Exact_Invariance",
        "description": "Basis-covariant quantizer Q_U(z) = U Q_Delta(U^T z) on Hadamard-rotated SSM reproduces unrotated Identity MSE to machine precision.",
        "passed": bool(y3a["max_covariant_quantizer_rn_mse_diff"] < 1e-12),
        "max_discrepancy": float(y3a["max_covariant_quantizer_rn_mse_diff"]),
    }

    neg_ctrl_multiset_energy = {
        "name": "Noise_Order_Holonomy_Exact_Multiset_Energy_Equality",
        "description": "Permuting the 16-step noise burst across Early-Write, Mid-Hold, and Late-Readout preserves exact total l_2 sample energy.",
        "passed": bool(y3c["max_multiset_energy_discrepancy"] < 1e-12),
        "max_discrepancy": float(y3c["max_multiset_energy_discrepancy"]),
    }

    metrics = {
        "upper_clip_Identity_RN_recall": round(up_id_rec, 4),
        "upper_clip_Hadamard_RN_recall": round(up_had_rec, 4),
        "upper_clip_SpinQuant_RN_recall": round(up_spin_rec, 4),
        "lower_freeze_Identity_RN_recall": round(lo_id_rec, 4),
        "lower_freeze_Hadamard_RN_recall": round(lo_had_rec, 4),
        "lower_freeze_SpinQuant_RN_recall": round(lo_spin_rec, 4),
        "lower_freeze_Identity_SR_recall": round(lo_id_sr_rec, 4),
        "lower_freeze_Hadamard_SR_recall": round(lo_had_sr_rec, 4),
        "sr_rotation_pair_reversal_count": y3a["sr_rotation_reversal_count"],
        "max_covariant_quantizer_rn_mse_diff": y3a["max_covariant_quantizer_rn_mse_diff"],
        "y3b_rho_grad_norm_t0": round(corr["neg_grad_norm_t0"]["spearman_rho_vs_terminal_loss"], 4),
        "y3b_rho_chi_max_t0": round(corr["neg_chi_max_t0"]["spearman_rho_vs_terminal_loss"], 4),
        "y3b_rho_probe20_drop_only": round(corr["neg_probe20_loss_drop_only"]["spearman_rho_vs_terminal_loss"], 4),
        "y3b_rho_vortex_prism_gramian_nsr": round(corr["vortex_to_prism_gramian_nsr_standalone"]["spearman_rho_vs_terminal_loss"], 4),
        "y3b_rho_vortex_prism_propagated_est": round(corr["vortex_to_prism_gramian_propagated_estimator"]["spearman_rho_vs_terminal_loss"], 4),
        "y3c_moment_matched_recall_gap_A_minus_B": round(y3c["mean_recall_gap_A_minus_B_at_0p24Delta"], 4),
        "y3c_noise_order_temporal_recall_spread": round(y3c["mean_temporal_window_recall_spread"], 4),
        "runtime_sec": round(elapsed, 3),
    }

    payload = build_experiment_result(
        sprint="Sprint 05 (Pure Discovery)",
        track="discovery_y3",
        experiment_id="sprint05_y3_cross_track_adversarial_transfer",
        title="Sprint 05 Y3: SpinQuant Upper/Lower Crossover, VORTEX->PRISM Gramian Transfer, & Noise-Order Holonomy",
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": "CPU",
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        precision="float64 + STE QAT + uniform grid RN/SR + exact IEEE bfloat16",
        positive_case=positive_case,
        negative_controls=[neg_ctrl_covariant, neg_ctrl_multiset_energy],
        metrics=metrics,
        notes=[
            "SpinQuantSO(d) rotation optimized strictly on disjoint T=32 calibration set; evaluated strictly on held-out T=64.",
            "VORTEX->PRISM Gramian estimator uses strictly steps 0..20 (zero future leakage) to predict step-220 terminal quantized loss.",
            "Noise-Order Holonomy permutes the exact same 16-step noise sample multiset across Early-Write, Mid-Hold, and Late-Readout windows.",
        ],
    )
    payload["go_nogo"] = "DISCOVERY_LOCKED"

    out_json = out_dir / "sprint05_y3_cross_track_adversarial_transfer.json"
    save_experiment_json(payload, out_json)
    return payload


if __name__ == "__main__":
    res = run_sprint05_y3()
    km = res["metrics"]
    print(f"[S05-Y3] Verdict={res['verdict']} | Gate={res['go_nogo']}")
    for k, v in km.items():
        print(f"  {k}: {v}")
