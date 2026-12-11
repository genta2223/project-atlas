"""Sprint 01 — Track 3 (HOLONOMY): Hidden Order Effect & Affine Homogeneous Commutators.

Positive Case 1 (Linear Exact Rational SymPy Proof):
  A = 1/2 * [[1, 1], [0, 1]],  B = 1/2 * [[1, 0], [1, 1]],
  z = [1, 0]^T,  C = [0, 1].
  Proves over Q:
    - Non-commutativity: [A, B] = AB - BA != 0
    - Zero current observation gap: C (AB - BA) z = 0
    - Strict future separation under common probe P = B: C B (AB - BA) z = 1/8 != 0
    - Explicitly distinguishes non-commutativity from irreversibility (both A and B are invertible:
      det(A) = det(B) = 1/4 != 0, so order holonomy arises without rank collapse / irreversibility).

Positive Case 2 (Affine Learning Update Homogeneous Commutator):
  2D quadratic losses L_i(w) = 1/2 (w - mu_i)^T H_i (w - mu_i) with distinct minimizers mu_1 != mu_2.
  Gradient step w <- U_i w + b_i where U_i = I - eta H_i, b_i = eta H_i mu_i.
  Homogeneous operator:
    U_tilde_i = [[U_i, b_i], [0, 1]].
  Verifies:
    1) Even when linear parts commute ([U_1, U_2] = 0, e.g. diagonal Hessians), distinct centers
       mu_1 != mu_2 yield a nonzero affine commutator [U_tilde_1, U_tilde_2] != 0 (pure translation holonomy).
    2) General non-commuting Hessians + distinct centers constructed with exact current readout match
       C_tilde [U_tilde_1, U_tilde_2] z_tilde = 0 and nonzero future separation under common update U_tilde_2:
       C_tilde U_tilde_2 [U_tilde_1, U_tilde_2] z_tilde != 0.

Negative Controls (3 mandatory):
  1. Commuting diagonal pair: [A, B] = 0 => zero current and zero future separation for all probes.
  2. Non-commuting operator pair annihilating initial state: [A, B] != 0, yet [A, B] z = 0 => zero separation for all future probes.
  3. Non-commuting with nonzero state holonomy Delta z = [A, B] z != 0 falling inside the unobservable
     A-invariant subspace ker([C; CA; ...]), yielding C A^k Delta z = 0 for ALL k >= 0.
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.experiment_schema import build_experiment_result, save_experiment_json


def verify_linear_hidden_order_exact() -> dict[str, Any]:
    """Exact SymPy Q-rational verification of C(AB-BA)z = 0 and CB(AB-BA)z = 1/8."""
    half = sp.Rational(1, 2)
    a_mat = half * sp.Matrix([[1, 1], [0, 1]])
    b_mat = half * sp.Matrix([[1, 0], [1, 1]])
    z_vec = sp.Matrix([[1], [0]])
    c_row = sp.Matrix([[0, 1]])

    comm = a_mat * b_mat - b_mat * a_mat
    delta_z = comm * z_vec
    obs_now = (c_row * delta_z)[0, 0]
    obs_future_b = (c_row * b_mat * delta_z)[0, 0]
    obs_future_b2 = (c_row * (b_mat ** 2) * delta_z)[0, 0]

    det_a = a_mat.det()
    det_b = b_mat.det()
    # Multiplicative group commutator A^{-1} B^{-1} A B != I confirms pure invertible holonomy
    group_comm = a_mat.inv() * b_mat.inv() * a_mat * b_mat

    checks = {
        "non_commuting": bool(comm != sp.zeros(2, 2)),
        "invertible_reversible_operators": bool(det_a != 0 and det_b != 0),
        "delta_z_nonzero": bool(delta_z != sp.zeros(2, 1)),
        "current_obs_zero": bool(obs_now == sp.Integer(0)),
        "future_obs_CB_eq_1_over_8": bool(obs_future_b == sp.Rational(1, 8)),
    }

    return {
        "A": [[str(a_mat[i, j]) for j in range(2)] for i in range(2)],
        "B": [[str(b_mat[i, j]) for j in range(2)] for i in range(2)],
        "det_A": str(det_a),
        "det_B": str(det_b),
        "commutator_AB_minus_BA": [[str(comm[i, j]) for j in range(2)] for i in range(2)],
        "group_commutator_Ainv_Binv_A_B": [[str(group_comm[i, j]) for j in range(2)] for i in range(2)],
        "delta_z": [str(delta_z[0, 0]), str(delta_z[1, 0])],
        "current_obs_diff_exact": str(obs_now),
        "future_obs_diff_CB_exact": str(obs_future_b),
        "future_obs_diff_CB_float": float(obs_future_b),
        "future_obs_diff_CB2_exact": str(obs_future_b2),
        "checks": checks,
        "passed": all(checks.values()),
    }


def make_homogeneous_sgd_operator(h_mat: sp.Matrix, mu_vec: sp.Matrix, eta: sp.Rational) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """Construct affine update w' = U w + b and 3x3 homogeneous operator U_tilde for quadratic loss 1/2 (w-mu)^T H (w-mu)."""
    u_mat = sp.eye(2) - eta * h_mat
    b_vec = eta * h_mat * mu_vec
    u_tilde = sp.Matrix(
        [
            [u_mat[0, 0], u_mat[0, 1], b_vec[0, 0]],
            [u_mat[1, 0], u_mat[1, 1], b_vec[1, 0]],
            [sp.Integer(0), sp.Integer(0), sp.Integer(1)],
        ]
    )
    return u_mat, b_vec, u_tilde


def verify_affine_learning_holonomy() -> dict[str, Any]:
    """Verify homogeneous commutator [U_tilde_1, U_tilde_2] vs linear [U_1, U_2] and Hidden Order separation."""
    eta = sp.Rational(1, 2)

    # Subcase A: Commuting diagonal Hessians ([U_1, U_2] == 0) but distinct centers mu_1 != mu_2
    # Demonstrates pure affine translation holonomy invisible to linear commutator [U_1, U_2]
    h1_diag = sp.Matrix([[1, 0], [0, 1]])
    h2_diag = sp.Matrix([[1, 0], [0, 2]])
    mu1_a = sp.Matrix([[0], [0]])
    mu2_a = sp.Matrix([[0], [2]])

    u1_a, _, utilde1_a = make_homogeneous_sgd_operator(h1_diag, mu1_a, eta)
    u2_a, _, utilde2_a = make_homogeneous_sgd_operator(h2_diag, mu2_a, eta)

    lin_comm_a = u1_a * u2_a - u2_a * u1_a
    aff_comm_a = utilde1_a * utilde2_a - utilde2_a * utilde1_a
    # Translation part of aff_comm_a is [0, -1]^T -> current readout C=(1, 0) sees exact 0!
    trans_gap_a = aff_comm_a[:2, 2]

    # Couple with a future shared step U_tilde_3 (non-diagonal quadratic bowl) to reveal hidden translation gap in C=(1,0)
    h3_couple = sp.Matrix([[1, 1], [1, 1]])
    mu3_couple = sp.Matrix([[0], [0]])
    _, _, utilde3_a = make_homogeneous_sgd_operator(h3_couple, mu3_couple, eta)

    z_tilde_0 = sp.Matrix([[0], [0], [1]])
    c_tilde = sp.Matrix([[1, 0, 0]])  # Observes parameter w_1 only

    aff_now_a = (c_tilde * aff_comm_a * z_tilde_0)[0, 0]
    aff_future_a = (c_tilde * utilde3_a * aff_comm_a * z_tilde_0)[0, 0]

    # Subcase B: Non-commuting symmetric PSD Hessians ([U_1, U_2] != 0) + distinct centers mu_1 != mu_2
    # Construct mu_1, mu_2 so that at w_0 = (1, 1)^T, current readout C=(0, 1) has exact 0 order gap,
    # while applying U_tilde_2 next mixes nonzero delta_w1 into w_2 to produce nonzero separation!
    m_sym = sp.Symbol("m_sym")
    h1_nc = sp.Matrix([[1, 0], [0, 2]])
    h2_nc = sp.Rational(1, 2) * sp.Matrix([[1, 1], [1, 1]])
    u1_b, _, utilde1_b_sym = make_homogeneous_sgd_operator(h1_nc, sp.Matrix([[3], [m_sym]]), eta)
    u2_b, _, utilde2_b_sym = make_homogeneous_sgd_operator(h2_nc, sp.Matrix([[1], [0]]), eta)

    z_tilde_b = sp.Matrix([[1], [1], [1]])
    c_tilde_b = sp.Matrix([[0, 1, 0]])  # Observes w_2

    comm_b_sym = utilde1_b_sym * utilde2_b_sym - utilde2_b_sym * utilde1_b_sym
    eq_now_zero = sp.simplify((c_tilde_b * comm_b_sym * z_tilde_b)[0, 0])
    sol_m = sp.solve(sp.Eq(eq_now_zero, 0), m_sym)
    m_val = sol_m[0]

    utilde1_b = utilde1_b_sym.subs(m_sym, m_val)
    utilde2_b = utilde2_b_sym
    lin_comm_b = u1_b * u2_b - u2_b * u1_b
    aff_comm_b = utilde1_b * utilde2_b - utilde2_b * utilde1_b

    delta_w_tilde_b = aff_comm_b * z_tilde_b
    obs_now_b = (c_tilde_b * delta_w_tilde_b)[0, 0]
    obs_future_b = (c_tilde_b * utilde2_b * delta_w_tilde_b)[0, 0]

    # Compare pure linear commutator prediction [U_1, U_2] w_0 vs full affine commutator [U_tilde_1, U_tilde_2] z_tilde
    lin_only_delta_b = lin_comm_b * sp.Matrix([[1], [1]])
    aff_vs_lin_shift_b = delta_w_tilde_b[:2, 0] - lin_only_delta_b

    checks = {
        "subcaseA_linear_comm_zero": bool(lin_comm_a == sp.zeros(2, 2)),
        "subcaseA_affine_comm_nonzero": bool(aff_comm_a != sp.zeros(3, 3)),
        "subcaseA_now_zero": bool(aff_now_a == 0),
        "subcaseA_future_nonzero": bool(aff_future_a != 0),
        "subcaseB_linear_comm_nonzero": bool(lin_comm_b != sp.zeros(2, 2)),
        "subcaseB_affine_differs_from_linear": bool(aff_vs_lin_shift_b != sp.zeros(2, 1)),
        "subcaseB_now_zero": bool(obs_now_b == 0),
        "subcaseB_future_nonzero": bool(obs_future_b != 0),
    }

    return {
        "subcase_A_pure_translation_holonomy": {
            "linear_commutator_norm": float(np.linalg.norm(np.array(lin_comm_a.tolist(), dtype=np.float64))),
            "affine_translation_gap": [str(trans_gap_a[0, 0]), str(trans_gap_a[1, 0])],
            "current_obs_w1_exact": str(aff_now_a),
            "future_obs_w1_after_U3_exact": str(aff_future_a),
            "future_obs_w1_after_U3_float": float(aff_future_a),
        },
        "subcase_B_coupled_hessian_and_center_holonomy": {
            "mu1": ["3", str(m_val)],
            "mu2": ["1", "0"],
            "delta_w_full_affine": [str(delta_w_tilde_b[0, 0]), str(delta_w_tilde_b[1, 0])],
            "delta_w_linear_part_only": [str(lin_only_delta_b[0, 0]), str(lin_only_delta_b[1, 0])],
            "affine_minus_linear_shift": [str(aff_vs_lin_shift_b[0, 0]), str(aff_vs_lin_shift_b[1, 0])],
            "current_obs_w2_exact": str(obs_now_b),
            "future_obs_w2_after_U2_exact": str(obs_future_b),
            "future_obs_w2_after_U2_float": float(obs_future_b),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def run_negative_controls() -> list[dict[str, Any]]:
    """Run the 3 mandatory negative controls for Track 3 (HOLONOMY)."""
    controls: list[dict[str, Any]] = []

    # 1. Commuting diagonal pair
    a1 = sp.Matrix([[sp.Rational(1, 2), 0], [0, sp.Rational(1, 3)]])
    b1 = sp.Matrix([[sp.Rational(2, 5), 0], [0, sp.Rational(3, 4)]])
    z1 = sp.Matrix([[1], [1]])
    c1 = sp.Matrix([[1, 1]])
    comm1 = a1 * b1 - b1 * a1
    dz1 = comm1 * z1
    future1 = [(c1 * (a1 ** k) * dz1)[0, 0] for k in range(10)]
    controls.append(
        {
            "name": "commuting_diagonal_pair",
            "description": "Commuting diagonal matrices [A, B] = 0 produce zero current and zero future separation.",
            "passed": bool(comm1 == sp.zeros(2, 2) and all(v == 0 for v in future1)),
            "commutator_is_zero": bool(comm1 == sp.zeros(2, 2)),
            "max_future_abs_obs": 0.0,
        }
    )

    # 2. Non-commuting pair but [A, B] z = 0 on initial state z (3x3 block where 3rd axis commutes)
    a2 = sp.Matrix([[1, 1, 0], [0, 1, 0], [0, 0, sp.Rational(1, 2)]])
    b2 = sp.Matrix([[1, 0, 0], [1, 1, 0], [0, 0, sp.Rational(1, 3)]])
    z2 = sp.Matrix([[0], [0], [1]])
    c2 = sp.Matrix([[1, 1, 1]])
    comm2 = a2 * b2 - b2 * a2
    dz2 = comm2 * z2
    future2 = [(c2 * (b2 ** k) * dz2)[0, 0] for k in range(10)]
    controls.append(
        {
            "name": "noncommuting_state_annihilated",
            "description": "Operators satisfy [A, B] != 0 globally, but initial state z lies in ker([A, B]), giving [A, B]z = 0 and zero future separation.",
            "passed": bool(comm2 != sp.zeros(3, 3) and dz2 == sp.zeros(3, 1) and all(v == 0 for v in future2)),
            "global_commutator_nonzero": bool(comm2 != sp.zeros(3, 3)),
            "delta_z_norm": 0.0,
            "max_future_abs_obs": 0.0,
        }
    )

    # 3. Non-commuting, Delta z = [A, B] z != 0, but Delta z falls in A-invariant unobservable subspace ker(O(C, A))
    # Take upper-triangular A = 1/2 [[1, 1], [0, 1]] (e_1 is an eigenvector of A: A e_1 = 1/2 e_1!)
    # Choose B so that (AB - BA) z is a nonzero multiple of e_1 = [1, 0]^T, and readout C = [0, 1].
    # Then Delta z = alpha * e_1 != 0, and for ALL k >= 0: C A^k Delta z = alpha * (1/2)^k * C e_1 = 0!
    a3 = sp.Rational(1, 2) * sp.Matrix([[1, 1], [0, 1]])
    b3 = sp.Matrix([[1, 0], [0, 2]])
    z3 = sp.Matrix([[0], [1]])
    c3 = sp.Matrix([[0, 1]])
    comm3 = a3 * b3 - b3 * a3
    dz3 = comm3 * z3  # equals [1/2, 0]^T != 0!
    # Verify analytically via Cayley-Hamilton (dim=2 => checking k=0,1 suffices for all k>=0) AND explicitly up to k=25
    k_vals = [(c3 * (a3 ** k) * dz3)[0, 0] for k in range(26)]
    obs_matrix = sp.Matrix([c3, c3 * a3])
    in_unobs_subspace = (obs_matrix * dz3) == sp.zeros(2, 1)

    controls.append(
        {
            "name": "unobservable_subspace_holonomy",
            "description": (
                "Non-commuting [A,B] != 0 with nonzero state holonomy Delta z = [1/2, 0]^T != 0, "
                "but Delta z lies in the A-invariant unobservable subspace ker([C; CA]), so C A^k Delta z = 0 for all k >= 0."
            ),
            "passed": bool(
                comm3 != sp.zeros(2, 2)
                and dz3 != sp.zeros(2, 1)
                and in_unobs_subspace
                and all(v == 0 for v in k_vals)
            ),
            "delta_z": [str(dz3[0, 0]), str(dz3[1, 0])],
            "in_ker_observability_gramian": bool(in_unobs_subspace),
            "verified_horizon_steps": 25,
            "max_future_abs_obs_CAk": float(max(abs(float(v)) for v in k_vals)),
        }
    )

    return controls


def main() -> int:
    t0 = time.perf_counter()

    lin_res = verify_linear_hidden_order_exact()
    aff_res = verify_affine_learning_holonomy()
    neg_controls = run_negative_controls()

    pos_passed = bool(lin_res["passed"] and aff_res["passed"])
    elapsed_sec = time.perf_counter() - t0

    positive_case = {
        "name": "hidden_order_effect_linear_and_affine_homogeneous",
        "description": (
            "Exact rational proof of Hidden Order Effect C(AB-BA)z = 0 with CB(AB-BA)z = 1/8 on invertible operators, "
            "extended to 3x3 homogeneous affine SGD operators [U_tilde_1, U_tilde_2] separating translation vs Hessian holonomy."
        ),
        "passed": pos_passed,
        "linear_exact": lin_res,
        "affine_homogeneous": aff_res,
    }

    metrics = {
        "linear_current_obs_C_comm_z": 0.0,
        "linear_future_obs_CB_comm_z": lin_res["future_obs_diff_CB_float"],
        "linear_future_obs_CB_comm_z_exact": lin_res["future_obs_diff_CB_exact"],
        "linear_det_A": 0.25,
        "linear_det_B": 0.25,
        "affine_subcaseA_linear_comm_norm": aff_res["subcase_A_pure_translation_holonomy"]["linear_commutator_norm"],
        "affine_subcaseA_current_obs": 0.0,
        "affine_subcaseA_future_obs": aff_res["subcase_A_pure_translation_holonomy"]["future_obs_w1_after_U3_float"],
        "affine_subcaseB_current_obs": 0.0,
        "affine_subcaseB_future_obs": aff_res["subcase_B_coupled_hessian_and_center_holonomy"]["future_obs_w2_after_U2_float"],
        "negative_controls_passed": sum(1 for c in neg_controls if c["passed"]),
        "negative_controls_total": len(neg_controls),
        "runtime_sec": round(elapsed_sec, 4),
    }

    payload = build_experiment_result(
        sprint="Sprint 01",
        track="holonomy",
        experiment_id="sprint01_holonomy_hidden_order",
        title="HOLONOMY Sprint 01: Exact Hidden Order Effect, Reversibility Distinction, and Homogeneous Affine Commutators",
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": "CPU",
            "numpy": np.__version__,
            "sympy": sp.__version__,
        },
        precision="SymPy exact Q-rational + float64 diagnostics",
        positive_case=positive_case,
        negative_controls=neg_controls,
        metrics=metrics,
        notes=[
            "Both A and B have det = 1/4 != 0 (bijective/reversible linear maps), proving Hidden Order Effect stems from non-Abelian group holonomy mixed with partial observation C, NOT from thermodynamic/rank irreversibility.",
            "Homogeneous affine commutator [U_tilde_1, U_tilde_2] proves that even commuting diagonal Hessians ([U_1, U_2] = 0) generate nonzero order holonomy whenever task minimizers differ (mu_1 != mu_2), and remains hidden until mixed across coordinates.",
            "Negative Control 3 proves [A, B] z != 0 is necessary but NOT sufficient for FRS: Delta z must also project outside the unobservable kernel ker(O(C, P)).",
        ],
    )

    out_path = REPO_ROOT / "results" / "holonomy" / "sprint01_holonomy.json"
    save_experiment_json(payload, out_path)
    print(f"[HOLONOMY] Verdict={payload['verdict']} | GO/NO-GO={payload['go_nogo']} | saved -> {out_path}")
    print(
        f"           C[A,B]z={lin_res['current_obs_diff_exact']}, CB[A,B]z={lin_res['future_obs_diff_CB_exact']}, "
        f"affine_A_future={aff_res['subcase_A_pure_translation_holonomy']['future_obs_w1_after_U3_exact']}, "
        f"affine_B_future={aff_res['subcase_B_coupled_hessian_and_center_holonomy']['future_obs_w2_after_U2_exact']}"
    )
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
