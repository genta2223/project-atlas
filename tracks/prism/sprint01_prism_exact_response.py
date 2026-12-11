"""Sprint 01 — Track 1 (PRISM): Exact Higher-Order Kernel Reorganization Response.

Positive case:
  Triple-product model f(a,b,c) = a*b*c, target y = 0, residual r = f - y = f.
  Model A: (1, 1, 2)
  Model B: (sqrt(x_*), sqrt(x_*), 2/x_*), where x_* = (sqrt(33) - 1) / 2.
  Proves symbolically via SymPy:
    - Exact current match: f_A = f_B = 2, K_A = K_B = 9, rdot_A = rdot_B = -18
    - Strict higher-order separation: Kdot_A = -96 != Kdot_B, rddot_A != rddot_B
  Integrates exact gradient flow dtheta/dt = -J(theta)^T r(theta) on t in [0, 1]
  using scipy.integrate.solve_ivp (DOP853, rtol=1e-12, atol=1e-14), measuring:
    - Divergence from fixed-NTK exponential decay r_fixed(t) = 2 * exp(-9*t)
    - Threshold crossing time differences Delta t_tau for residual thresholds
    - Directionality index Gamma(theta, r) = (r^T Kdot r) / (r^T r)

Negative control:
  Bilinear model f(a,b) = a*b at (1, 2) vs (2, 1), proving identical f_0, K_0,
  Kdot_0, rddot_0, and finite-time gradient-flow trajectories.
"""

from __future__ import annotations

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


def symbolic_triple_product_analysis() -> dict[str, Any]:
    """Run exact algebraic verification in SymPy for the triple-product model f(a,b,c)=abc."""
    a, b, c = sp.symbols("a b c", real=True)
    f_expr = a * b * c
    j_vec = sp.Matrix([sp.diff(f_expr, a), sp.diff(f_expr, b), sp.diff(f_expr, c)])
    k_expr = (j_vec.T * j_vec)[0]

    # Gradient flow with y = 0, L = 1/2 (f - y)^2 => r = f, dtheta/dt = -J^T r
    theta_dot = -j_vec * f_expr
    grad_k = sp.Matrix([sp.diff(k_expr, a), sp.diff(k_expr, b), sp.diff(k_expr, c)])

    # P_2(theta)[r] = DK(theta)[-J(theta)^T r] = grad_K . theta_dot (scalar 1x1 operator)
    k_dot_expr = sp.simplify((grad_k.T * theta_dot)[0])
    r_dot_expr = sp.simplify(-k_expr * f_expr)
    r_ddot_expr = sp.simplify(-k_dot_expr * f_expr - k_expr * r_dot_expr)
    # Since r is scalar != 0, Gamma(theta, r) = (r * Kdot * r) / (r * r) = Kdot
    gamma_expr = k_dot_expr

    x_star = (sp.sqrt(33) - 1) / sp.Integer(2)
    sqrt_x = sp.sqrt(x_star)

    subs_a = {a: sp.Integer(1), b: sp.Integer(1), c: sp.Integer(2)}
    subs_b = {a: sqrt_x, b: sqrt_x, c: sp.Integer(2) / x_star}

    f_a = sp.simplify(f_expr.subs(subs_a))
    f_b = sp.simplify(f_expr.subs(subs_b))
    k_a = sp.simplify(k_expr.subs(subs_a))
    k_b = sp.simplify(k_expr.subs(subs_b))
    rdot_a = sp.simplify(r_dot_expr.subs(subs_a))
    rdot_b = sp.simplify(r_dot_expr.subs(subs_b))

    kdot_a = sp.simplify(k_dot_expr.subs(subs_a))
    kdot_b = sp.simplify(sp.radsimp(sp.simplify(k_dot_expr.subs(subs_b))))
    rddot_a = sp.simplify(r_ddot_expr.subs(subs_a))
    rddot_b = sp.simplify(sp.radsimp(sp.simplify(r_ddot_expr.subs(subs_b))))
    gamma_a = sp.simplify(gamma_expr.subs(subs_a))
    gamma_b = sp.simplify(sp.radsimp(sp.simplify(gamma_expr.subs(subs_b))))

    diff_f = sp.simplify(f_a - f_b)
    diff_k = sp.simplify(k_a - k_b)
    diff_rdot = sp.simplify(rdot_a - rdot_b)
    diff_kdot = sp.simplify(kdot_a - kdot_b)
    diff_rddot = sp.simplify(rddot_a - rddot_b)

    exact_checks = {
        "f_A_eq_2": bool(f_a == 2),
        "f_B_eq_2": bool(f_b == 2),
        "f_match": bool(diff_f == 0),
        "K_A_eq_9": bool(k_a == 9),
        "K_B_eq_9": bool(k_b == 9),
        "K_match": bool(diff_k == 0),
        "rdot_match": bool(diff_rdot == 0),
        "Kdot_A_eq_minus_96": bool(kdot_a == -96),
        "Kdot_separated": bool(diff_kdot != 0),
        "rddot_separated": bool(diff_rddot != 0),
    }

    return {
        "x_star_exact": str(x_star),
        "x_star_float": float(x_star.evalf(30)),
        "formulas": {
            "K": str(sp.factor(k_expr)),
            "K_dot": str(sp.factor(k_dot_expr)),
            "r_dot": str(sp.factor(r_dot_expr)),
            "r_ddot": str(sp.factor(r_ddot_expr)),
        },
        "model_A": {
            "theta0": [1.0, 1.0, 2.0],
            "f0_exact": str(f_a),
            "K0_exact": str(k_a),
            "rdot0_exact": str(rdot_a),
            "Kdot0_exact": str(kdot_a),
            "Kdot0_float": float(kdot_a.evalf(30)),
            "rddot0_exact": str(rddot_a),
            "rddot0_float": float(rddot_a.evalf(30)),
            "Gamma0_float": float(gamma_a.evalf(30)),
        },
        "model_B": {
            "theta0": [
                float(sqrt_x.evalf(30)),
                float(sqrt_x.evalf(30)),
                float((sp.Integer(2) / x_star).evalf(30)),
            ],
            "f0_exact": str(f_b),
            "K0_exact": str(k_b),
            "rdot0_exact": str(rdot_b),
            "Kdot0_exact": str(kdot_b),
            "Kdot0_float": float(kdot_b.evalf(30)),
            "rddot0_exact": str(rddot_b),
            "rddot0_float": float(rddot_b.evalf(30)),
            "Gamma0_float": float(gamma_b.evalf(30)),
        },
        "differences": {
            "Kdot_A_minus_Kdot_B_exact": str(diff_kdot),
            "Kdot_A_minus_Kdot_B_float": float(diff_kdot.evalf(30)),
            "rddot_A_minus_rddot_B_exact": str(diff_rddot),
            "rddot_A_minus_rddot_B_float": float(diff_rddot.evalf(30)),
        },
        "checks": exact_checks,
        "passed": all(exact_checks.values()),
    }


def integrate_triple_product_ode(theta0: list[float], t_grid: np.ndarray, thresholds: list[float]) -> dict[str, Any]:
    """Integrate gradient flow dtheta/dt = -J(theta)^T r(theta) for f(a,b,c)=abc, y=0."""

    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        a_v, b_v, c_v = state
        r_v = a_v * b_v * c_v
        j_v = np.array([b_v * c_v, a_v * c_v, a_v * b_v], dtype=np.float64)
        return -j_v * r_v

    events = []
    for tau in thresholds:
        def make_event(level: float):
            def ev(_t: float, state: np.ndarray) -> float:
                return float(state[0] * state[1] * state[2] - level)
            ev.terminal = False
            ev.direction = -1.0
            return ev
        events.append(make_event(tau))

    sol = solve_ivp(
        rhs,
        t_span=(float(t_grid[0]), float(t_grid[-1])),
        y0=np.array(theta0, dtype=np.float64),
        method="DOP853",
        t_eval=t_grid,
        events=events,
        rtol=1e-12,
        atol=1e-14,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    a_arr, b_arr, c_arr = sol.y[0], sol.y[1], sol.y[2]
    r_arr = a_arr * b_arr * c_arr
    k_arr = (b_arr * c_arr) ** 2 + (a_arr * c_arr) ** 2 + (a_arr * b_arr) ** 2
    # Kdot = -4 * r^2 * (a^2 + b^2 + c^2)
    kdot_arr = -4.0 * (r_arr ** 2) * (a_arr ** 2 + b_arr ** 2 + c_arr ** 2)
    # Gamma(theta, r) = (r^T Kdot r)/(r^T r) = Kdot for 1D output when r != 0
    gamma_arr = kdot_arr.copy()

    crossing_times: dict[str, float | None] = {}
    for idx, tau in enumerate(thresholds):
        ev_times = sol.t_events[idx]
        crossing_times[f"r={tau}"] = float(ev_times[0]) if len(ev_times) > 0 else None

    return {
        "r": r_arr,
        "K": k_arr,
        "Kdot": kdot_arr,
        "Gamma": gamma_arr,
        "crossing_times": crossing_times,
        "final_theta": [float(a_arr[-1]), float(b_arr[-1]), float(c_arr[-1])],
    }


def run_negative_control_bilinear(t_grid: np.ndarray) -> dict[str, Any]:
    """Negative control: f(a,b) = a*b at (1,2) vs (2,1)."""
    a, b = sp.symbols("a b", real=True)
    f_expr = a * b
    j_vec = sp.Matrix([b, a])
    k_expr = (j_vec.T * j_vec)[0]
    theta_dot = -j_vec * f_expr
    grad_k = sp.Matrix([sp.diff(k_expr, a), sp.diff(k_expr, b)])
    kdot_expr = sp.simplify((grad_k.T * theta_dot)[0])

    s1 = {a: sp.Integer(1), b: sp.Integer(2)}
    s2 = {a: sp.Integer(2), b: sp.Integer(1)}

    sym_match = (
        sp.simplify(f_expr.subs(s1) - f_expr.subs(s2)) == 0
        and sp.simplify(k_expr.subs(s1) - k_expr.subs(s2)) == 0
        and sp.simplify(kdot_expr.subs(s1) - kdot_expr.subs(s2)) == 0
    )

    def rhs_bi(_t: float, state: np.ndarray) -> np.ndarray:
        av, bv = state
        rv = av * bv
        return -np.array([bv * rv, av * rv], dtype=np.float64)

    sol_1 = solve_ivp(
        rhs_bi,
        (float(t_grid[0]), float(t_grid[-1])),
        np.array([1.0, 2.0], dtype=np.float64),
        method="DOP853",
        t_eval=t_grid,
        rtol=1e-12,
        atol=1e-14,
    )
    sol_2 = solve_ivp(
        rhs_bi,
        (float(t_grid[0]), float(t_grid[-1])),
        np.array([2.0, 1.0], dtype=np.float64),
        method="DOP853",
        t_eval=t_grid,
        rtol=1e-12,
        atol=1e-14,
    )

    r1 = sol_1.y[0] * sol_1.y[1]
    r2 = sol_2.y[0] * sol_2.y[1]
    k1 = sol_1.y[0] ** 2 + sol_1.y[1] ** 2
    k2 = sol_2.y[0] ** 2 + sol_2.y[1] ** 2
    kdot1 = -4.0 * (r1 ** 2)
    kdot2 = -4.0 * (r2 ** 2)

    max_r_diff = float(np.max(np.abs(r1 - r2)))
    max_k_diff = float(np.max(np.abs(k1 - k2)))
    max_kdot_diff = float(np.max(np.abs(kdot1 - kdot2)))

    passed = bool(
        sym_match
        and sol_1.success
        and sol_2.success
        and max_r_diff < 1e-13
        and max_k_diff < 1e-13
        and max_kdot_diff < 1e-13
    )

    return {
        "name": "bilinear_permutation_symmetry",
        "description": "Bilinear model f(a,b)=ab at (1,2) vs (2,1): identical f0=2, K0=5, Kdot0=-16, and identical finite-time trajectories.",
        "passed": passed,
        "f0": float(f_expr.subs(s1)),
        "K0": float(k_expr.subs(s1)),
        "Kdot0": float(kdot_expr.subs(s1)),
        "max_abs_r_diff": max_r_diff,
        "max_abs_K_diff": max_k_diff,
        "max_abs_Kdot_diff": max_kdot_diff,
    }


def main() -> int:
    t0 = time.perf_counter()
    sym_res = symbolic_triple_product_analysis()

    t_grid = np.linspace(0.0, 1.0, 2001, dtype=np.float64)
    thresholds = [1.0, 0.5, 0.2]

    traj_a = integrate_triple_product_ode(sym_res["model_A"]["theta0"], t_grid, thresholds)
    traj_b = integrate_triple_product_ode(sym_res["model_B"]["theta0"], t_grid, thresholds)

    # Fixed-NTK baseline r_fixed(t) = r0 * exp(-K0 * t) = 2 * exp(-9 * t)
    r_fixed = 2.0 * np.exp(-9.0 * t_grid)

    abs_diff_ab = np.abs(traj_a["r"] - traj_b["r"])
    max_idx = int(np.argmax(abs_diff_ab))
    max_r_sep = float(abs_diff_ab[max_idx])
    t_at_max_r_sep = float(t_grid[max_idx])
    l2_r_sep = float(math.sqrt(float(np.trapezoid((traj_a["r"] - traj_b["r"]) ** 2, t_grid))))

    max_dev_fixed_a = float(np.max(np.abs(traj_a["r"] - r_fixed)))
    max_dev_fixed_b = float(np.max(np.abs(traj_b["r"] - r_fixed)))
    max_k_sep = float(np.max(np.abs(traj_a["K"] - traj_b["K"])))

    crossing_diffs: dict[str, float] = {}
    for key in traj_a["crossing_times"]:
        ta = traj_a["crossing_times"][key]
        tb = traj_b["crossing_times"][key]
        if ta is not None and tb is not None:
            crossing_diffs[key] = float(tb - ta)

    neg_ctrl = run_negative_control_bilinear(t_grid)

    ode_sep_ok = (
        max_r_sep > 1e-2
        and l2_r_sep > 1e-3
        and max_dev_fixed_a > 0.1
        and max_dev_fixed_b > 0.1
        and all(abs(v) > 1e-3 for v in crossing_diffs.values())
    )
    pos_passed = bool(sym_res["passed"] and ode_sep_ok)
    elapsed_sec = time.perf_counter() - t0

    positive_case = {
        "name": "triple_product_exact_f0_K0_match_higher_order_separation",
        "description": (
            "f(a,b,c)=abc at A=(1,1,2) vs B=(sqrt(x_*),sqrt(x_*),2/x_*) with x_*=(sqrt(33)-1)/2, y=0. "
            "Exact f0=2, K0=9, rdot0=-18 match; strict Kdot0 (-96 vs -87.2853) and finite-time ODE separation."
        ),
        "passed": pos_passed,
        "symbolic": sym_res,
        "ode_summary": {
            "t_span": [0.0, 1.0],
            "num_points": int(len(t_grid)),
            "solver": "DOP853 (rtol=1e-12, atol=1e-14)",
            "max_abs_r_separation": max_r_sep,
            "time_of_max_r_separation": t_at_max_r_sep,
            "l2_trajectory_distance_r": l2_r_sep,
            "max_abs_K_separation": max_k_sep,
            "max_deviation_from_fixed_NTK_A": max_dev_fixed_a,
            "max_deviation_from_fixed_NTK_B": max_dev_fixed_b,
            "r_at_t1_A": float(traj_a["r"][-1]),
            "r_at_t1_B": float(traj_b["r"][-1]),
            "r_at_t1_fixed_NTK": float(r_fixed[-1]),
            "K_at_t1_A": float(traj_a["K"][-1]),
            "K_at_t1_B": float(traj_b["K"][-1]),
            "Gamma_t0_A": float(traj_a["Gamma"][0]),
            "Gamma_t0_B": float(traj_b["Gamma"][0]),
            "crossing_times_A": traj_a["crossing_times"],
            "crossing_times_B": traj_b["crossing_times"],
            "crossing_time_diff_B_minus_A": crossing_diffs,
        },
    }

    metrics = {
        "f0_A": 2.0,
        "f0_B": 2.0,
        "K0_A": 9.0,
        "K0_B": 9.0,
        "rdot0_A": -18.0,
        "rdot0_B": -18.0,
        "Kdot0_A": sym_res["model_A"]["Kdot0_float"],
        "Kdot0_B": sym_res["model_B"]["Kdot0_float"],
        "Delta_Kdot0_A_minus_B": sym_res["differences"]["Kdot_A_minus_Kdot_B_float"],
        "Gamma0_A": sym_res["model_A"]["Gamma0_float"],
        "Gamma0_B": sym_res["model_B"]["Gamma0_float"],
        "rddot0_A": sym_res["model_A"]["rddot0_float"],
        "rddot0_B": sym_res["model_B"]["rddot0_float"],
        "max_finite_time_r_separation": max_r_sep,
        "t_at_max_r_separation": t_at_max_r_sep,
        "l2_r_separation_0_1": l2_r_sep,
        "crossing_time_diff_r05_B_minus_A": crossing_diffs.get("r=0.5", 0.0),
        "negative_control_max_r_diff": neg_ctrl["max_abs_r_diff"],
        "runtime_sec": round(elapsed_sec, 4),
    }

    payload = build_experiment_result(
        sprint="Sprint 01",
        track="prism",
        experiment_id="sprint01_prism_exact_response",
        title="PRISM Sprint 01: Exact (f0, K0)-Matched Higher-Order NTK Reorganization & Finite-Time Separation",
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": "CPU",
            "numpy": np.__version__,
            "sympy": sp.__version__,
        },
        precision="float64 + SymPy exact algebraic",
        positive_case=positive_case,
        negative_controls=[neg_ctrl],
        metrics=metrics,
        notes=[
            "Model B experiences milder kernel collapse (Kdot0_B = -87.2853 vs Kdot0_A = -96.0), preserving larger NTK K(t) along gradient flow and converging faster than Model A despite exact (f0, K0, rdot0) equivalence at t=0.",
            "Bilinear negative control confirms zero spurious drift under exact permutation symmetry.",
        ],
    )

    out_path = REPO_ROOT / "results" / "prism" / "sprint01_prism.json"
    save_experiment_json(payload, out_path)
    print(f"[PRISM] Verdict={payload['verdict']} | GO/NO-GO={payload['go_nogo']} | saved -> {out_path}")
    print(
        f"        Kdot0_A={metrics['Kdot0_A']:.4f}, Kdot0_B={metrics['Kdot0_B']:.4f}, "
        f"max|r_A-r_B|={max_r_sep:.6e} @ t={t_at_max_r_sep:.4f}, neg_diff={neg_ctrl['max_abs_r_diff']:.2e}"
    )
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
