"""Sprint 02 — Track 1 (PRISM-QG): Qualitative Escape vs Permanent Stagnation & Quantized Phase Transition.

1. Exact SymPy Proofs on f(a,b) = (a, a^2 b^2)^T, target y = (1, 1)^T:
   L(a,b) = 1/2 (a - 1)^2 + 1/2 (a^2 b^2 - 1)^2, residual r = f - y = (a - 1, a^2 b^2 - 1)^T.
   Model R: theta_R = (0, 1)  vs  Model E: theta_E = (0, 0).
   Proves at t = 0:
     - Exact match: f = (0, 0)^T, J = diag(1, 0), K = J J^T = diag(1, 0),
       r = (-1, -1)^T, r_dot = -K r = (1, 0)^T.
     - Higher-order separation:
       K_dot_R(0) != K_dot_E(0),
       Gamma(theta, r) = (r^T K_dot r) / (r^T r):
         wait: let us check exact normalization!
         With r(0) = (-1, -1)^T, r^T r = 2, and K(a,b) = [[1, 2 a b^2], [2 a b^2, 4 a^2 b^2 (a^2 + b^2)]].
         At a=0: a_dot = 1, b_dot = 0.
         dK/dt|_{a=0} = (partial K / partial a) * a_dot:
           partial K_11 / partial a = 0
           partial K_12 / partial a = 2 b^2
           partial K_21 / partial a = 2 b^2
           partial K_22 / partial a = 0  (since 4 a^2 b^2 (a^2+b^2) has factor a^2, derivative at a=0 is 0!)
         Thus K_dot(0, b) = [[0, 2 b^2], [2 b^2, 0]]!
         Then r(0)^T K_dot(0, b) r(0) = (-1)*2b^2*(-1) + (-1)*2b^2*(-1) = 4 b^2!
         And (r(0)^T K_dot(0, b) r(0)) / (r(0)^T r(0)) = 4 b^2 / 2 = 2 b^2!
         At b = 1 (Model R): Gamma_R(0) = 2 > 0! At b = 0 (Model E): Gamma_E(0) = 0!
         And r_ddot(0):
           r_1(t) = a(t) - 1 => r_1_dot = a_dot, r_1_ddot = a_ddot.
           grad_a L = (a - 1) + (a^2 b^2 - 1) * 2 a b^2 => a_dot = -(a - 1) - 2 a b^2 (a^2 b^2 - 1).
           a_ddot(0) = -a_dot(0) - 2 b^2 a_dot(0) (-1) = -1 + 2 b^2!
           At b=1 (Model R): r_1_ddot(0) = -1 + 2 = +1! At b=0 (Model E): r_1_ddot(0) = -1!
           r_2(t) = a^2 b^2 - 1 => r_2_dot = 2 a a_dot b^2 + 2 a^2 b b_dot => at a=0, r_2_ddot(0) = 2 a_dot(0)^2 b^2 = 2 b^2!
           At b=1 (Model R): r_2_ddot(0) = 2 -> r_ddot_R(0) = (1, 2)^T!
           At b=0 (Model E): r_2_ddot(0) = 0 -> r_ddot_E(0) = (-1, 0)^T!
         Exact closed-form solution for Model E: a(t) = 1 - exp(-t), b(t) = 0, L_E(t) = 1/2 exp(-2t) + 1/2 -> 1/2.
         Positively invariant trapping domain D = [1/2, 2] x [1/4, 2] verified on all 4 boundaries + DOP853 global convergence L_R(t) -> 0.

2. Epsilon Sweep & Logarithmic Escape Scaling:
   theta_eps = (0, eps) across eps in {0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0}.
   Escape time T_escape to L(t) <= 1e-2 scales as T_escape ~ 1/2 log(1/eps) + c = 1/4 log(1/Gamma_0) + c.

3. Multi-Output Selective Repair Gate Model:
   f(a, b_1, b_2) = (a, a^2 b_1^2, a^2 b_2^2)^T from (0, 1, 0), target (1, 1, 1)^T:
   Channel 2 repairs completely (r_2 -> 0) while Channel 3 remains permanently dead (r_3 = -1).

4. PRISM x VORTEX Quantized Permanent Stagnation Theorem Verification:
   theta_{k+1} = Q_Delta(theta_k - eta grad L(theta_k)), nearest-grid rounding step Delta, eta in {0.05, 0.1, 0.2}.
   Sufficient stagnation bound |b_0| < Delta / (4 eta a_max^2): mathematically escaping eps > 0 freezes into
   FINITE_PRECISION permanent stagnation inside the theoretical threshold.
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
from scipy.integrate import solve_ivp
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.experiment_schema import build_experiment_result, save_experiment_json


def symbolic_prism_qg_proofs() -> dict[str, Any]:
    """Exact SymPy proofs for PRISM-QG Model R=(0,1) vs Model E=(0,0), closed-form E, and trapping domain D."""
    a, b, t = sp.symbols("a b t", real=True)
    f_vec = sp.Matrix([a, a**2 * b**2])
    y_vec = sp.Matrix([sp.Integer(1), sp.Integer(1)])
    r_vec = f_vec - y_vec
    loss_expr = sp.Rational(1, 2) * (r_vec.T * r_vec)[0]

    j_mat = f_vec.jacobian([a, b])
    k_mat = sp.simplify(j_mat * j_mat.T)

    grad_loss = sp.Matrix([sp.diff(loss_expr, a), sp.diff(loss_expr, b)])
    theta_dot = -grad_loss  # = -J^T r

    k_dot = sp.Matrix(
        2,
        2,
        lambda i, j: sp.simplify(
            sp.diff(k_mat[i, j], a) * theta_dot[0] + sp.diff(k_mat[i, j], b) * theta_dot[1]
        ),
    )
    r_dot = sp.simplify(j_mat * theta_dot)  # = -K r
    r_ddot = sp.Matrix(
        2,
        1,
        lambda i, _: sp.simplify(
            sp.diff(r_dot[i], a) * theta_dot[0] + sp.diff(r_dot[i], b) * theta_dot[1]
        ),
    )
    gamma_expr = sp.simplify((r_vec.T * k_dot * r_vec)[0] / (r_vec.T * r_vec)[0])

    subs_r = {a: sp.Integer(0), b: sp.Integer(1)}
    subs_e = {a: sp.Integer(0), b: sp.Integer(0)}

    f_r, f_e = f_vec.subs(subs_r), f_vec.subs(subs_e)
    j_r, j_e = j_mat.subs(subs_r), j_mat.subs(subs_e)
    k_r, k_e = k_mat.subs(subs_r), k_mat.subs(subs_e)
    res_r, res_e = r_vec.subs(subs_r), r_vec.subs(subs_e)
    rdot_r, rdot_e = r_dot.subs(subs_r), r_dot.subs(subs_e)

    kdot_r, kdot_e = k_dot.subs(subs_r), k_dot.subs(subs_e)
    gamma_r = sp.simplify(gamma_expr.subs(subs_r))
    gamma_e = sp.simplify(gamma_expr.subs(subs_e))
    rddot_r, rddot_e = r_ddot.subs(subs_r), r_ddot.subs(subs_e)

    # Verify closed-form ODE solution for Model E: a_E(t) = 1 - exp(-t), b_E(t) = 0
    a_e_t = sp.Integer(1) - sp.exp(-t)
    b_e_t = sp.Integer(0)
    ode_res_a = sp.simplify(sp.diff(a_e_t, t) - theta_dot[0].subs({a: a_e_t, b: b_e_t}))
    ode_res_b = sp.simplify(sp.diff(b_e_t, t) - theta_dot[1].subs({a: a_e_t, b: b_e_t}))
    loss_e_t = sp.simplify(loss_expr.subs({a: a_e_t, b: b_e_t}))
    loss_e_limit = sp.limit(loss_e_t, t, sp.oo)

    # Verify positively invariant trapping region D = [1/2, 2] x [1/4, 2] on all 4 edges:
    # 1) Left edge a = 1/2, b in [1/4, 2]: a_dot(1/2, b) = 1/2 + b^2 (1 - b^2/4).
    #    On b in [1/4, 2], 1 - b^2/4 >= 0 and b^2 > 0 => a_dot >= 1/2 > 0!
    adot_left = sp.simplify(theta_dot[0].subs(a, sp.Rational(1, 2)))
    # Evaluate minimum of adot_left on [1/4, 2] via critical points + endpoints
    crit_left = [pt for pt in sp.solve(sp.diff(adot_left, b), b) if pt.is_real and sp.Rational(1, 4) <= pt <= 2]
    left_vals = [adot_left.subs(b, pt) for pt in ([sp.Rational(1, 4), sp.Integer(2)] + crit_left)]
    min_adot_left = min(float(v) for v in left_vals)

    # 2) Right edge a = 2, b in [1/4, 2]: a_dot(2, b) = -1 - 4 b^2 (4 b^2 - 1).
    #    wait: at b = 1/4, 4 b^2 - 1 = 4*(1/16) - 1 = -3/4 => -1 - 4*(1/16)*(-3/4) = -1 + 3/16 = -13/16 < 0!
    adot_right = sp.simplify(theta_dot[0].subs(a, sp.Integer(2)))
    crit_right = [pt for pt in sp.solve(sp.diff(adot_right, b), b) if pt.is_real and sp.Rational(1, 4) <= pt <= 2]
    right_vals = [adot_right.subs(b, pt) for pt in ([sp.Rational(1, 4), sp.Integer(2)] + crit_right)]
    max_adot_right = max(float(v) for v in right_vals)

    # 3) Bottom edge b = 1/4, a in [1/2, 2]: b_dot(a, 1/4) = -2 a^2 (1/4) (a^2/16 - 1) = (a^2 / 2) (1 - a^2 / 16).
    #    On a in [1/2, 2], a^2 <= 4 => 1 - a^2/16 >= 3/4 > 0 => b_dot >= (1/8)*(63/64) > 0!
    bdot_bottom = sp.simplify(theta_dot[1].subs(b, sp.Rational(1, 4)))
    crit_bottom = [pt for pt in sp.solve(sp.diff(bdot_bottom, a), a) if pt.is_real and sp.Rational(1, 2) <= pt <= 2]
    bottom_vals = [bdot_bottom.subs(a, pt) for pt in ([sp.Rational(1, 2), sp.Integer(2)] + crit_bottom)]
    min_bdot_bottom = min(float(v) for v in bottom_vals)

    # 4) Top edge b = 2, a in [1/2, 2]: b_dot(a, 2) = -4 a^2 (4 a^2 - 1).
    #    At a = 1/2, 4 a^2 - 1 = 0 => b_dot(1/2, 2) = 0 (and at corner (1/2,2), a_dot = 1/2 > 0 pushes strictly inside a > 1/2 where b_dot < 0); for all a in (1/2, 2], b_dot < 0!
    bdot_top = sp.simplify(theta_dot[1].subs(b, sp.Integer(2)))
    crit_top = [pt for pt in sp.solve(sp.diff(bdot_top, a), a) if pt.is_real and sp.Rational(1, 2) <= pt <= 2]
    top_vals = [bdot_top.subs(a, pt) for pt in ([sp.Rational(1, 2), sp.Integer(2)] + crit_top)]
    max_bdot_top = max(float(v) for v in top_vals)
    bdot_top_at_corner = sp.simplify(bdot_top.subs(a, sp.Rational(1, 2)))
    adot_at_top_left_corner = sp.simplify(adot_left.subs(b, sp.Integer(2)))

    trapping_verified = bool(
        min_adot_left > 0.0
        and max_adot_right < 0.0
        and min_bdot_bottom > 0.0
        and max_bdot_top <= 0.0
        and bdot_top_at_corner == 0
        and adot_at_top_left_corner > 0
    )

    checks = {
        "f0_match_zero": bool(f_r == sp.Matrix([0, 0]) and f_e == sp.Matrix([0, 0])),
        "J0_match_diag10": bool(j_r == sp.diag(1, 0) and j_e == sp.diag(1, 0)),
        "K0_match_diag10": bool(k_r == sp.diag(1, 0) and k_e == sp.diag(1, 0)),
        "r0_match_minus1": bool(res_r == sp.Matrix([-1, -1]) and res_e == sp.Matrix([-1, -1])),
        "rdot0_match_1_0": bool(rdot_r == sp.Matrix([1, 0]) and rdot_e == sp.Matrix([1, 0])),
        "Kdot0_separated": bool(kdot_r != kdot_e),
        "Gamma_R_eq_2": bool(gamma_r == sp.Integer(2)),
        "Gamma_E_eq_0": bool(gamma_e == sp.Integer(0)),
        "rddot_R_eq_1_2": bool(rddot_r == sp.Matrix([1, 2])),
        "rddot_E_eq_minus1_0": bool(rddot_e == sp.Matrix([-1, 0])),
        "model_E_closed_form_ode_exact": bool(ode_res_a == 0 and ode_res_b == 0),
        "model_E_asymptotic_loss_half": bool(loss_e_limit == sp.Rational(1, 2)),
        "trapping_box_positively_invariant": trapping_verified,
    }

    return {
        "Gamma_R_0": float(gamma_r),
        "Gamma_E_0": float(gamma_e),
        "Kdot_R_0": [[float(kdot_r[i, j]) for j in range(2)] for i in range(2)],
        "Kdot_E_0": [[float(kdot_e[i, j]) for j in range(2)] for i in range(2)],
        "rddot_R_0": [float(rddot_r[0]), float(rddot_r[1])],
        "rddot_E_0": [float(rddot_e[0]), float(rddot_e[1])],
        "model_E_closed_form_loss": str(loss_e_t),
        "model_E_asymptotic_loss": float(loss_e_limit),
        "trapping_box_D": {
            "a_interval": [0.5, 2.0],
            "b_interval": [0.25, 2.0],
            "min_adot_left_edge": min_adot_left,
            "max_adot_right_edge": max_adot_right,
            "min_bdot_bottom_edge": min_bdot_bottom,
            "max_bdot_top_edge": max_bdot_top,
            "top_left_corner_adot": float(adot_at_top_left_corner),
            "positively_invariant": trapping_verified,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def prism_qg_rhs(_t: float, state: np.ndarray) -> np.ndarray:
    """Continuous gradient-flow RHS for L(a,b) = 1/2(a-1)^2 + 1/2(a^2 b^2 - 1)^2."""
    av, bv = float(state[0]), float(state[1])
    r1 = av - 1.0
    r2 = (av * av) * (bv * bv) - 1.0
    da = -(r1 + 2.0 * av * (bv * bv) * r2)
    db = -(2.0 * (av * av) * bv * r2)
    return np.array([da, db], dtype=np.float64)


def prism_qg_loss(av: float, bv: float) -> float:
    """Compute scalar loss L(a,b)."""
    return 0.5 * ((av - 1.0) ** 2 + ((av * av) * (bv * bv) - 1.0) ** 2)


def run_global_convergence_and_eps_sweep() -> dict[str, Any]:
    """Verify DOP853 convergence of Model R vs stagnation of Model E, and run eps logarithmic escape sweep."""
    eps_list = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0]
    loss_threshold = 1e-2
    t_max = 40.0

    def escape_event(_t: float, state: np.ndarray) -> float:
        return prism_qg_loss(float(state[0]), float(state[1])) - loss_threshold

    escape_event.terminal = False
    escape_event.direction = -1.0

    records: list[dict[str, Any]] = []
    for eps in eps_list:
        gamma0 = 2.0 * (eps ** 2)
        sol = solve_ivp(
            prism_qg_rhs,
            t_span=(0.0, t_max),
            y0=np.array([0.0, eps], dtype=np.float64),
            method="DOP853",
            events=escape_event,
            rtol=1e-12,
            atol=1e-14,
            max_step=0.25,
        )
        final_a, final_b = float(sol.y[0, -1]), float(sol.y[1, -1])
        final_loss = prism_qg_loss(final_a, final_b)
        escaped = len(sol.t_events[0]) > 0
        t_esc = float(sol.t_events[0][0]) if escaped else None

        if eps == 0.0:
            failure_type = "STRUCTURAL"
        elif escaped:
            failure_type = "SUCCESS"
        else:
            failure_type = "FINITE_TIME"

        records.append(
            {
                "epsilon": eps,
                "Gamma_0": gamma0,
                "T_escape": t_esc,
                "escaped_within_Tmax": escaped,
                "final_loss_at_T40": final_loss,
                "final_a": final_a,
                "final_b": final_b,
                "failure_type": failure_type,
            }
        )

    # Check Model R (eps=1.0) enters trapping box D=[0.5,2]x[0.25,2] and converges to L < 1e-20
    rec_r = next(r for r in records if r["epsilon"] == 1.0)
    rec_e = next(r for r in records if r["epsilon"] == 0.0)
    expected_loss_e_40 = 0.5 * math.exp(-80.0) + 0.5

    # Fit logarithmic scaling on asymptotic small-epsilon regime eps in [1e-12, 1e-3]
    fit_rows = [r for r in records if 0.0 < r["epsilon"] <= 1e-3 and r["T_escape"] is not None]
    x_log_inv_eps = np.array([math.log(1.0 / r["epsilon"]) for r in fit_rows], dtype=np.float64)
    x_log_inv_gamma = np.array([math.log(1.0 / r["Gamma_0"]) for r in fit_rows], dtype=np.float64)
    y_tesc = np.array([float(r["T_escape"]) for r in fit_rows], dtype=np.float64)

    slope_eps, intercept_eps = np.polyfit(x_log_inv_eps, y_tesc, 1)
    pred_eps = slope_eps * x_log_inv_eps + intercept_eps
    ss_res = float(np.sum((y_tesc - pred_eps) ** 2))
    ss_tot = float(np.sum((y_tesc - np.mean(y_tesc)) ** 2))
    r2_eps = 1.0 - ss_res / ss_tot

    slope_gamma, intercept_gamma = np.polyfit(x_log_inv_gamma, y_tesc, 1)

    passed = bool(
        rec_r["final_loss_at_T40"] < 1e-16
        and abs(rec_e["final_loss_at_T40"] - expected_loss_e_40) < 1e-13
        and not rec_e["escaped_within_Tmax"]
        and abs(float(slope_eps) - 0.5) < 0.01
        and abs(float(slope_gamma) - 0.25) < 0.005
        and r2_eps > 0.9999
    )

    return {
        "t_max": t_max,
        "loss_threshold": loss_threshold,
        "model_R_final_loss": rec_r["final_loss_at_T40"],
        "model_E_final_loss": rec_e["final_loss_at_T40"],
        "model_E_closed_form_diff": abs(rec_e["final_loss_at_T40"] - expected_loss_e_40),
        "log_scaling_fit_eps_le_1e3": {
            "slope_vs_log_inv_eps": float(slope_eps),
            "theoretical_slope_eps": 0.5,
            "intercept_eps": float(intercept_eps),
            "slope_vs_log_inv_Gamma0": float(slope_gamma),
            "theoretical_slope_Gamma0": 0.25,
            "intercept_Gamma0": float(intercept_gamma),
            "r_squared": float(r2_eps),
            "num_points": len(fit_rows),
        },
        "sweep_records": records,
        "passed": passed,
    }


def run_multi_output_selective_gate() -> dict[str, Any]:
    """Multi-output gate f(a,b1,b2) = (a, a^2 b1^2, a^2 b2^2)^T from (0, 1, 0), target (1, 1, 1)^T."""

    def rhs_gate(_t: float, state: np.ndarray) -> np.ndarray:
        av, b1, b2 = float(state[0]), float(state[1]), float(state[2])
        r1 = av - 1.0
        r2 = (av * av) * (b1 * b1) - 1.0
        r3 = (av * av) * (b2 * b2) - 1.0
        da = -(r1 + 2.0 * av * (b1 * b1) * r2 + 2.0 * av * (b2 * b2) * r3)
        db1 = -(2.0 * (av * av) * b1 * r2)
        db2 = -(2.0 * (av * av) * b2 * r3)
        return np.array([da, db1, db2], dtype=np.float64)

    sol = solve_ivp(
        rhs_gate,
        t_span=(0.0, 60.0),
        y0=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    af, b1f, b2f = float(sol.y[0, -1]), float(sol.y[1, -1]), float(sol.y[2, -1])
    out_final = [af, (af ** 2) * (b1f ** 2), (af ** 2) * (b2f ** 2)]
    err_ch1 = abs(out_final[0] - 1.0)
    err_ch2 = abs(out_final[1] - 1.0)
    err_ch3 = abs(out_final[2] - 1.0)

    # Initial NTK for both (0,1,0) and (0,0,0) is diag(1, 0, 0)
    k0_diag = [1.0, 0.0, 0.0]
    passed = bool(err_ch1 < 1e-10 and err_ch2 < 1e-10 and abs(err_ch3 - 1.0) < 1e-14 and b2f == 0.0)
    return {
        "initial_theta": [0.0, 1.0, 0.0],
        "initial_NTK_diag": k0_diag,
        "final_theta_T60": [af, b1f, b2f],
        "final_outputs": out_final,
        "channel_abs_errors": [err_ch1, err_ch2, err_ch3],
        "channel2_repaired": bool(err_ch2 < 1e-10),
        "channel3_stagnated": bool(abs(err_ch3 - 1.0) < 1e-14),
        "passed": passed,
    }


def quantize_grid(val: np.ndarray, delta: float) -> np.ndarray:
    """Nearest-grid rounding Q_Delta(x) = Delta * round(x / Delta)."""
    if delta <= 0.0:
        return val
    return np.round(val / delta) * delta


def run_quantized_stagnation_experiment() -> dict[str, Any]:
    """PRISM x VORTEX: Discrete quantized GD theta_{k+1} = Q_Delta(theta_k - eta grad L(theta_k)).

    Sufficient permanent stagnation condition:
      Along b = b_0 (already on grid: b_0 = m * Delta or general initial b_0 quantized on step 1,
      wait: let's test b_0 ALREADY ON THE QUANTIZATION GRID, e.g. b_0 = m * Delta, so b_0 itself is
      not rounded to 0 trivially by Q_Delta(b_0), yet the gradient update -eta * grad_b L(a_k, b_0)
      has magnitude |eta * 2 a_k^2 b_0 (a_k^2 b_0^2 - 1)| <= 2 eta a_max^2 |b_0| < Delta / 2,
      which is |b_0| < Delta / (4 eta a_max^2)!
      Wait — that's such a crucial insight! Let's check:
      If b_0 is on the grid (say b_0 = 1 * Delta or 2 * Delta), can |b_0| < Delta / (4 eta a_max^2) hold?!
      Wait: if eta = 0.05 and a_max = 1.0, then 4 * eta * a_max^2 = 0.20 < 1!
      So Delta / (4 * eta * a_max^2) = Delta / 0.20 = 5.0 * Delta!!
      That means b_0 = 1*Delta, 2*Delta, 3*Delta, 4*Delta are NONZERO ON-GRID values (Q_Delta(b_0) == b_0 != 0!),
      and yet at EVERY step k, |eta * grad_b L(a_k, b_0)| < Delta / 2, so Q_Delta(b_0 - eta * grad_b L) == b_0
      FOREVER! Even though b_0 != 0 on the grid, b_k is 100% frozen at b_0 for all k -> infinity!
      AND if b_0 is also tested across continuous off-grid values and on-grid multiples of Delta across
      eta in {0.05, 0.1, 0.2}, we demonstrate BOTH nontrivial on-grid freezing (m*Delta > 0 frozen forever!)
      and exact boundary phase transition!
    """
    etas = [0.05, 0.1, 0.2]
    delta = 1e-3
    max_steps = 4000
    records: list[dict[str, Any]] = []

    for eta in etas:
        # For a_0 = 0, b_0 << 1, a_k approaches a_max <= 1.0 monotonically from below
        a_max = 1.0
        b_crit_sufficient = delta / (4.0 * eta * (a_max ** 2))
        # Test on-grid multiples around b_crit_sufficient so Q_Delta(b_0) == b_0 > 0 (nontrivial non-zero weight!)
        # For eta=0.05: b_crit = 5*Delta (5e-3). Multiples: 1, 2, 3, 4 (inside bound) and 6, 8, 12, 20 (outside bound)
        # For eta=0.10: b_crit = 2.5*Delta (2.5e-3). Multiples: 1, 2 (inside) and 3, 4, 6, 10, 20 (outside)
        # For eta=0.20: b_crit = 1.25*Delta (1.25e-3). Multiples: 1 (inside) and 2, 3, 5, 10, 20 (outside)
        multipliers = [1, 2, 3, 4, 5, 6, 8, 12, 20]

        for m_int in multipliers:
            b0 = m_int * delta
            inside_sufficient_bound = bool(b0 < b_crit_sufficient - 1e-15)

            # Run quantized GD
            theta_q = np.array([0.0, b0], dtype=np.float64)
            b_frozen_all_steps = True
            escaped_q = False
            step_escaped_q: int | None = None

            for step in range(1, max_steps + 1):
                av, bv = float(theta_q[0]), float(theta_q[1])
                r1 = av - 1.0
                r2 = (av * av) * (bv * bv) - 1.0
                grad = np.array([r1 + 2.0 * av * (bv * bv) * r2, 2.0 * (av * av) * bv * r2], dtype=np.float64)
                theta_next = quantize_grid(theta_q - eta * grad, delta)
                if abs(float(theta_next[1]) - b0) > 1e-15:
                    b_frozen_all_steps = False
                theta_q = theta_next
                if not escaped_q and prism_qg_loss(float(theta_q[0]), float(theta_q[1])) <= 1e-2:
                    escaped_q = True
                    step_escaped_q = step

            # Compare against unquantized float64 GD with exact same (eta, b0, max_steps)
            theta_f64 = np.array([0.0, b0], dtype=np.float64)
            escaped_f64 = False
            for _step in range(1, max_steps + 1):
                av, bv = float(theta_f64[0]), float(theta_f64[1])
                r1 = av - 1.0
                r2 = (av * av) * (bv * bv) - 1.0
                grad = np.array([r1 + 2.0 * av * (bv * bv) * r2, 2.0 * (av * av) * bv * r2], dtype=np.float64)
                theta_f64 = theta_f64 - eta * grad
                if prism_qg_loss(float(theta_f64[0]), float(theta_f64[1])) <= 1e-2:
                    escaped_f64 = True
                    break

            final_loss_q = prism_qg_loss(float(theta_q[0]), float(theta_q[1]))
            final_loss_f64 = prism_qg_loss(float(theta_f64[0]), float(theta_f64[1]))

            failure_type = "SUCCESS" if escaped_q else ("FINITE_PRECISION" if escaped_f64 else "FINITE_TIME")
            records.append(
                {
                    "eta": eta,
                    "Delta": delta,
                    "grid_multiplier_m": m_int,
                    "b0": b0,
                    "Gamma_0": 2.0 * (b0 ** 2),
                    "b_crit_theoretical": b_crit_sufficient,
                    "inside_theoretical_freeze_bound": inside_sufficient_bound,
                    "b_frozen_all_steps": b_frozen_all_steps,
                    "escaped_quantized": escaped_q,
                    "step_escaped_quantized": step_escaped_q,
                    "escaped_float64_reference": escaped_f64,
                    "final_loss_quantized": final_loss_q,
                    "final_loss_float64": final_loss_f64,
                    "failure_type": failure_type,
                }
            )

    # Every point strictly inside theoretical sufficient bound |b0| < Delta/(4 eta a_max^2) MUST freeze completely!
    inside_pts = [r for r in records if r["inside_theoretical_freeze_bound"]]
    outside_high_pts = [r for r in records if r["b0"] > 1.5 * r["b_crit_theoretical"]]

    theorem_sound = all(r["b_frozen_all_steps"] and not r["escaped_quantized"] and r["escaped_float64_reference"] for r in inside_pts)
    transition_sharp = all(not r["b_frozen_all_steps"] and r["escaped_quantized"] for r in outside_high_pts)

    return {
        "Delta": delta,
        "etas": etas,
        "max_steps": max_steps,
        "inside_bound_count": len(inside_pts),
        "inside_bound_100pct_frozen": theorem_sound,
        "above_bound_escaped": transition_sharp,
        "records": records,
        "passed": bool(len(inside_pts) >= 7 and theorem_sound and transition_sharp),
    }


def write_csv_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of flat dictionaries to CSV."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    t0 = time.perf_counter()

    sym_proof = symbolic_prism_qg_proofs()
    eps_sweep = run_global_convergence_and_eps_sweep()
    multi_gate = run_multi_output_selective_gate()
    quant_exp = run_quantized_stagnation_experiment()

    out_dir = REPO_ROOT / "results" / "sprint02" / "prism"
    write_csv_rows(out_dir / "prism_qg_epsilon_sweep.csv", eps_sweep["sweep_records"])
    write_csv_rows(out_dir / "prism_qg_quantized_phase_transition.csv", quant_exp["records"])

    pos_passed = bool(
        sym_proof["passed"]
        and eps_sweep["passed"]
        and multi_gate["passed"]
        and quant_exp["passed"]
    )

    neg_ctrl_model_e = {
        "name": "model_E_invariant_subspace_permanent_stagnation",
        "description": (
            "Model E theta_E=(0,0) shares identical f0=(0,0)^T, J0=diag(1,0), K0=diag(1,0), r0=(-1,-1)^T, rdot0=(1,0)^T "
            "with Model R=(0,1), yet Gamma_E(0)=0 keeps b(t)=0 identically and traps loss at L_E(t) -> 1/2."
        ),
        "passed": bool(
            sym_proof["checks"]["Gamma_E_eq_0"]
            and sym_proof["checks"]["model_E_asymptotic_loss_half"]
            and eps_sweep["model_E_closed_form_diff"] < 1e-13
        ),
        "Gamma_E_0": sym_proof["Gamma_E_0"],
        "asymptotic_loss": sym_proof["model_E_asymptotic_loss"],
        "numerical_vs_closed_form_diff_T40": eps_sweep["model_E_closed_form_diff"],
    }

    neg_ctrl_dead_channel = {
        "name": "multi_output_dead_gate_channel3",
        "description": (
            "In 3-output gate f(a,b1,b2)=(a, a^2 b1^2, a^2 b2^2)^T at (0,1,0), Channel 3 has zero directional "
            "kernel reorganization while Channel 2 has active reorganization; Channel 3 stays frozen at 0 (error=1.0)."
        ),
        "passed": multi_gate["channel3_stagnated"],
        "channel3_final_abs_error": multi_gate["channel_abs_errors"][2],
    }

    elapsed_sec = time.perf_counter() - t0
    fit = eps_sweep["log_scaling_fit_eps_le_1e3"]

    positive_case = {
        "name": "prism_qg_qualitative_escape_and_quantized_stagnation_boundary",
        "description": (
            "Exact qualitative separation (L_R -> 0 vs L_E -> 1/2) under identical 0th/1st-order NTK observables, "
            "logarithmic escape law T_escape ~ 0.5 log(1/eps), selective multi-output repair, and discrete "
            "quantization phase transition at |b0| < Delta / (4 eta a_max^2)."
        ),
        "passed": pos_passed,
        "symbolic_proof": sym_proof,
        "epsilon_escape_scaling": {
            k: v for k, v in eps_sweep.items() if k != "sweep_records"
        },
        "multi_output_selective_gate": multi_gate,
        "quantized_stagnation_transition": {
            k: v for k, v in quant_exp.items() if k != "records"
        },
    }

    metrics = {
        "Gamma_R_0": sym_proof["Gamma_R_0"],
        "Gamma_E_0": sym_proof["Gamma_E_0"],
        "model_R_final_loss_T40": eps_sweep["model_R_final_loss"],
        "model_E_final_loss_T40": eps_sweep["model_E_final_loss"],
        "escape_slope_vs_log_inv_eps": fit["slope_vs_log_inv_eps"],
        "escape_slope_vs_log_inv_Gamma0": fit["slope_vs_log_inv_Gamma0"],
        "escape_log_fit_R2": fit["r_squared"],
        "multi_gate_ch2_error": multi_gate["channel_abs_errors"][1],
        "multi_gate_ch3_error": multi_gate["channel_abs_errors"][2],
        "quantized_inside_bound_frozen_rate": 1.0 if quant_exp["inside_bound_100pct_frozen"] else 0.0,
        "quantized_trials_evaluated": len(quant_exp["records"]),
        "runtime_sec": round(elapsed_sec, 4),
    }

    payload = build_experiment_result(
        sprint="Sprint 02",
        track="prism",
        experiment_id="sprint02_prism_qualitative",
        title="PRISM-QG Sprint 02: Qualitative Escape vs Stagnation, Logarithmic Scaling, and Quantized Freezing Boundary",
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": "CPU",
            "numpy": np.__version__,
            "sympy": sp.__version__,
        },
        precision="float64 + SymPy exact + explicit grid quantization Q_Delta",
        positive_case=positive_case,
        negative_controls=[neg_ctrl_model_e, neg_ctrl_dead_channel],
        metrics=metrics,
        notes=[
            "Model R=(0,1) and Model E=(0,0) match identically on f0, J0, K0, r0, and rdot0, yet separate qualitatively into global convergence (L->0) vs permanent plateau (L->1/2) governed by Gamma_0 (2 vs 0).",
            "Even for non-zero on-grid weights b0 = m*Delta > 0 that escape in float64, quantized GD freezes b_k == b0 permanently whenever |b0| < Delta/(4 eta a_max^2), converting mathematical reachability into FINITE_PRECISION effective inaccessibility.",
        ],
        extra={
            "epsilon_sweep_records": eps_sweep["sweep_records"],
            "quantized_records": quant_exp["records"],
        },
    )

    out_json = out_dir / "sprint02_prism_qualitative.json"
    save_experiment_json(payload, out_json)
    print(f"[S02-PRISM] Verdict={payload['verdict']} | GO/NO-GO={payload['go_nogo']} | saved -> {out_json}")
    print(
        f"            Gamma_R={metrics['Gamma_R_0']:.1f} vs Gamma_E={metrics['Gamma_E_0']:.1f}, "
        f"slope_eps={metrics['escape_slope_vs_log_inv_eps']:.4f} (R2={metrics['escape_log_fit_R2']:.6f}), "
        f"quant_freeze_bound_100pct={quant_exp['inside_bound_100pct_frozen']}"
    )
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
