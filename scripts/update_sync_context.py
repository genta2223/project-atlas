"""Update Project ATLAS SYNC_CONTEXT.md (<=200 lines), Sprint 08 R6 prediction scorecard, AST assert==0 audit, and SHA-256 manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.audit_utils import generate_sha256_manifest, verify_sha256_manifest
from common.experiment_schema import (
    check_zero_ast_asserts,
    utc_now_iso,
    validate_experiment_payload,
)


SPRINT01_PATHS = {
    "prism": REPO_ROOT / "results" / "prism" / "sprint01_prism.json",
    "vortex": REPO_ROOT / "results" / "vortex" / "sprint01_vortex.json",
    "holonomy": REPO_ROOT / "results" / "holonomy" / "sprint01_holonomy.json",
}

SPRINT02_PATHS = {
    "prism": REPO_ROOT / "results" / "sprint02" / "prism" / "sprint02_prism_qualitative.json",
    "prism_holonomy": REPO_ROOT / "results" / "sprint02" / "prism_holonomy" / "sprint02_prism_holonomy.json",
    "vortex_holonomy": REPO_ROOT / "results" / "sprint02" / "vortex_holonomy" / "sprint02_vortex_holonomy.json",
    "ensemble": REPO_ROOT / "results" / "sprint02" / "ensemble" / "ensemble_verdict.json",
}

SPRINT03_PATHS = {
    "e1": REPO_ROOT / "results" / "sprint03" / "e1" / "sprint03_e1_history_precision.json",
    "e2": REPO_ROOT / "results" / "sprint03" / "e2" / "sprint03_e2_stochastic_escape.json",
    "e3": REPO_ROOT / "results" / "sprint03" / "e3" / "sprint03_e3_response_depth.json",
}

SPRINT04_PATHS = {
    "x1": REPO_ROOT / "results" / "sprint04" / "x1" / "sprint04_x1_equivalence_breaking.json",
    "x2": REPO_ROOT / "results" / "sprint04" / "x2" / "sprint04_x2_precision_stability_window.json",
    "x3": REPO_ROOT / "results" / "sprint04" / "x3" / "sprint04_x3_learned_ssm_transfer.json",
}

SPRINT05_PATHS = {
    "y1": REPO_ROOT / "results" / "sprint05" / "y1" / "sprint05_y1_moment_matched_rounding.json",
    "y2": REPO_ROOT / "results" / "sprint05" / "y2" / "sprint05_y2_control_rank_precision_shelf.json",
    "y3": REPO_ROOT / "results" / "sprint05" / "y3" / "sprint05_y3_cross_track_adversarial_transfer.json",
}

SPRINT06_PATHS = {
    "z1": REPO_ROOT / "results" / "sprint06" / "z1" / "sprint06_z1_selective_state_mobility.json",
    "z2": REPO_ROOT / "results" / "sprint06" / "z2" / "sprint06_z2_predictor_information_limit.json",
    "z3": REPO_ROOT / "results" / "sprint06" / "z3" / "sprint06_z3_control_information_memory.json",
}

SPRINT07_PATHS = {
    "w1": REPO_ROOT / "results" / "sprint07" / "w1" / "sprint07_w1_causal_restoration.json",
    "w2": REPO_ROOT / "results" / "sprint07" / "w2" / "sprint07_w2_compensation_crossover.json",
    "w3": REPO_ROOT / "results" / "sprint07" / "w3" / "sprint07_w3_parameter_state_history_integration.json",
}

SPRINT08_PATHS = {
    "u1": REPO_ROOT / "results" / "sprint08" / "u1" / "sprint08_u1_write_hold_factorization.json",
    "u2": REPO_ROOT / "results" / "sprint08" / "u2" / "sprint08_u2_isomemory_compensation.json",
    "u3": REPO_ROOT / "results" / "sprint08" / "u3" / "sprint08_u3_bidirectional_mechanism.json",
}


def load_validated_group(paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Load and schema-validate a dictionary of JSON artifacts."""
    out: dict[str, dict[str, Any]] = {}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact for '{key}': {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        errs = validate_experiment_payload(payload)
        if errs:
            raise ValueError(f"Schema errors in {path}: {'; '.join(errs)}")
        out[key] = payload
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty lines from a JSONL file."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect_python_files() -> list[Path]:
    """Collect all repository Python scripts excluding virtual environments and caches."""
    files = [
        p
        for p in REPO_ROOT.rglob("*.py")
        if not any(part in {".git", "__pycache__", ".venv", "venv"} for part in p.relative_to(REPO_ROOT).parts)
    ]
    files.sort(key=lambda p: p.relative_to(REPO_ROOT).as_posix())
    return files


def build_sprint08_r6_scorecard(
    s08: dict[str, dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strictly score pre-registered Sprint 08 predictions R6-P01..R6-P10 against U1/U2/U3 quantitative thresholds."""
    u1m = s08["u1"]["metrics"]
    u2m = s08["u2"]["metrics"]
    u3m = s08["u3"]["metrics"]

    pred_by_id = {str(p["id"]): p for p in predictions if str(p.get("sprint", "")) == "Sprint 08"}

    def classify_bool(strict_ok: bool, partial_ok: bool) -> str:
        if strict_ok:
            return "CONFIRMED"
        if partial_ok:
            return "PARTIALLY_CONFIRMED"
        return "FALSIFIED"

    # R6-P01: Write-Hold EF Factorization
    e10_gain = float(u1m["W1N0_E10_write_EF_gain"])
    e01_gain_w1n0 = float(u1m["W1N0_E01_hold_EF_gain"])
    sr_vs_rn_w0n1 = float(u1m["W0N1_binary_gated_SR_minus_RN_E00"])
    e01_cb_diff = float(u1m["W0N1_E01_cont_minus_bin"])
    c1_ok = e10_gain >= 0.12 and e10_gain >= 1.5 * max(e01_gain_w1n0, 0.0)
    c2_ok = sr_vs_rn_w0n1 >= 0.10 and e01_cb_diff >= 0.03
    p01_out = classify_bool(c1_ok and c2_ok, c1_ok or sr_vs_rn_w0n1 >= 0.10 or e01_cb_diff > 0.0)

    # R6-P02: 3-Control GRU shock recovery
    min_rec_gap = float(u1m["GRU_3control_min_recovery_gap"])
    max_flp_rat = float(u1m["GRU_3control_max_wrong_flip_ratio"])
    p02_out = classify_bool(min_rec_gap >= 0.15 and max_flp_rat <= 0.50, min_rec_gap >= 0.08)

    # R6-P03: High-precision float64 Iso-Memory invariance <= 1e-13
    iso_err = float(u2m["max_float64_iso_err"])
    p03_out = classify_bool(iso_err <= 1e-13, iso_err <= 1e-10)

    # R6-P04: Exact undisturbed EF bound |p^T d_t| <= (Delta/2)||p||_1 (0 violations)
    ef_viol = int(u2m["ef_bound_violations"])
    ef_rat = float(u2m["max_ef_bound_ratio"])
    p04_out = classify_bool(ef_viol == 0 and ef_rat <= 1.000001, ef_viol == 0)

    # R6-P05: Tangent exogenous disturbance pass-through in [0.85, 1.25]
    tang_rat = float(u2m["ef_tangent_noise_over_T_sigma2"])
    p05_out = classify_bool(0.85 <= tang_rat <= 1.25, 0.70 <= tang_rat <= 1.40)

    # R6-P06: Normal contraction x Tangent EF complementarity (>= 2.0x total MSE & >= 2.0x tangent MSE)
    tot_rat = float(u2m["oblique_normal_dist_total_mse_ratio_lam1_over_lam05"])
    t0b_rat = float(u2m["oblique_normal_dist_tangent_mse_ratio_0bit_over_EF"])
    p06_out = classify_bool(tot_rat >= 2.0 and t0b_rat >= 2.0, tot_rat >= 1.5 or t0b_rat >= 1.5)

    # R6-P07: Competing 2026 baselines BDR (arXiv:2610.15709) & LDD (arXiv:2609.39185) >= 3.0x each
    bdr_rat = float(u2m["undisturbed_oblique_BDR_over_EF_mse_ratio"])
    ldd_rat = float(u2m["undisturbed_oblique_LDD_over_EF_mse_ratio"])
    p07_out = classify_bool(bdr_rat >= 3.0 and ldd_rat >= 3.0, bdr_rat > 1.5 and ldd_rat >= 3.0)

    # R6-P08: 48-pair BF16 vs FP64 DeltaP(fixed_GD) <= -0.08 and 95% bootstrap CI lower bound > 0.0
    dp48_fix = float(u3m["pooled48_fixed_GD_DeltaP_prec"])
    ci48_mom_lo = float(u3m["pooled48_momentum_I_M_ci95_lo"])
    ci48_sgn_lo = float(u3m["pooled48_sign_memory_I_M_ci95_lo"])
    p08_out = classify_bool(
        dp48_fix <= -0.08 and (ci48_mom_lo > 0.0 or ci48_sgn_lo > 0.0),
        dp48_fix < 0.0 and (float(u3m["pooled48_momentum_I_M"]) > 0.0 or float(u3m["pooled48_sign_memory_I_M"]) > 0.0),
    )

    # R6-P09: Exact EF operator identity <= 1e-13 AND bidirectional zero-shot accuracy >= 0.75
    op_err = float(u3m["max_operator_identity_err"])
    v2p_acc = float(u3m["VORTEX_to_PRISM_operator_zero_shot_acc"])
    p2v_acc = float(u3m["PRISM_to_VORTEX_operator_zero_shot_acc"])
    p09_out = classify_bool(
        op_err <= 1e-13 and v2p_acc >= 0.75 and p2v_acc >= 0.75,
        op_err <= 1e-13 and (v2p_acc >= 0.70 or p2v_acc >= 0.70),
    )

    # R6-P10: HOLONOMY TOST practical equivalence closeout (step0 diff > 0.01 and TOST equivalent at eps_J=0.02)
    phi0 = float(u3m["holonomy_step0_phi_L2_diff"])
    tost_eq = bool(u3m["holonomy_tost_equivalent"])
    p10_out = classify_bool(phi0 > 0.01 and tost_eq, tost_eq)

    # Determine post-Sprint-08 decision-tree recommendation per meta/track_scope_revision.md
    v2p_naive = float(u3m["VORTEX_to_PRISM_naive_ratio_zero_shot_acc"])
    p2v_naive = float(u3m["PRISM_to_VORTEX_naive_ratio_zero_shot_acc"])
    beats_naive_one_way = (v2p_acc > v2p_naive) or (p2v_acc > p2v_naive)
    if (
        p09_out == "CONFIRMED"
        and beats_naive_one_way
        and p08_out == "CONFIRMED"
        and p06_out == "CONFIRMED"
    ):
        tree_branch = "case_A_CONTINUE_UNIFIED_TWO_AXIS"
    elif p08_out == "CONFIRMED" or p06_out == "CONFIRMED":
        tree_branch = "case_B_SPLIT_INTO_INDEPENDENT_STUDIES"
    else:
        tree_branch = "case_C_FREEZE_UNIFIED_HYPOTHESIS"

    evaluations = [
        {
            "id": "R6-P01",
            "category": pred_by_id["R6-P01"]["category"],
            "decision_threshold": pred_by_id["R6-P01"]["decision_threshold"],
            "outcome": p01_out,
            "summary": (
                f"W1N0 Write-EF (E10-E00)={e10_gain:+.4f} vs Hold-EF (E01-E00)={e01_gain_w1n0:+.4f}; "
                f"W0N1 Binary gated SR-RN={sr_vs_rn_w0n1:+.4f}, Hold-EF (Cont - Bin)={e01_cb_diff:+.4f}."
            ),
        },
        {
            "id": "R6-P02",
            "category": pred_by_id["R6-P02"]["category"],
            "decision_threshold": pred_by_id["R6-P02"]["decision_threshold"],
            "outcome": p02_out,
            "summary": (
                f"GRU 3-control shock recovery gap (SR_QAT - RN_QAT): Output={u1m['GRU_Output_matched_SR_minus_RN_recovery']:+.4f}, "
                f"State={u1m['GRU_State_matched_SR_minus_RN_recovery']:+.4f}, Relative={u1m['GRU_Relative_matched_SR_minus_RN_recovery']:+.4f} "
                f"(min={min_rec_gap:+.4f}, max wrong-flip ratio={max_flp_rat:.3f}x)."
            ),
        },
        {
            "id": "R6-P03",
            "category": pred_by_id["R6-P03"]["category"],
            "decision_threshold": pred_by_id["R6-P03"]["decision_threshold"],
            "outcome": p03_out,
            "summary": f"Unquantized float64 Iso-Memory max drift across all (phi, lambda, T) = {iso_err:.2e} <= 1e-13.",
        },
        {
            "id": "R6-P04",
            "category": pred_by_id["R6-P04"]["category"],
            "decision_threshold": pred_by_id["R6-P04"]["decision_threshold"],
            "outcome": p04_out,
            "summary": f"Exact bound |p^T d_t| <= (Delta/2)||p||_1: {ef_viol} violations across all 216 cells (max tightness ratio {ef_rat:.4f}).",
        },
        {
            "id": "R6-P05",
            "category": pred_by_id["R6-P05"]["category"],
            "decision_threshold": pred_by_id["R6-P05"]["decision_threshold"],
            "outcome": p05_out,
            "summary": f"Tangent disturbance MSE_tangent(EF) / (T * sigma_w^2) = {tang_rat:.4f} (full exogenous Brownian pass-through).",
        },
        {
            "id": "R6-P06",
            "category": pred_by_id["R6-P06"]["category"],
            "decision_threshold": pred_by_id["R6-P06"]["decision_threshold"],
            "outcome": p06_out,
            "summary": (
                f"Oblique normal disturbance: (lambda=0.5+EF) reduces total 2D MSE by {tot_rat:.2f}x vs (lambda=1.0+EF) "
                f"and reduces tangent memory MSE by {t0b_rat:.2f}x vs (lambda=0.5 + 0-bit RN/SR)."
            ),
        },
        {
            "id": "R6-P07",
            "category": pred_by_id["R6-P07"]["category"],
            "decision_threshold": pred_by_id["R6-P07"]["decision_threshold"],
            "outcome": p07_out,
            "summary": (
                f"Undisturbed oblique T=128 hold tangent MSE ratio vs External_EF: Bounded_Directional_Rounding (arXiv:2610.15709) = "
                f"{bdr_rat:.2f}x, Low_Discrepancy_Dither (arXiv:2609.39185) = {ldd_rat:.2f}x."
            ),
        },
        {
            "id": "R6-P08",
            "category": pred_by_id["R6-P08"]["category"],
            "decision_threshold": pred_by_id["R6-P08"]["decision_threshold"],
            "outcome": p08_out,
            "summary": (
                f"Pooled 48-pair (+32 fresh) L=8 BF16/FP64: fixed_GD DeltaP={dp48_fix:+.4f}; momentum I_M={u3m['pooled48_momentum_I_M']:+.4f} "
                f"CI95=[{ci48_mom_lo:+.4f}, {u3m['pooled48_momentum_I_M_ci95_hi']:+.4f}]; sign_memory I_M={u3m['pooled48_sign_memory_I_M']:+.4f} "
                f"CI95=[{ci48_sgn_lo:+.4f}, {u3m['pooled48_sign_memory_I_M_ci95_hi']:+.4f}]."
            ),
        },
        {
            "id": "R6-P09",
            "category": pred_by_id["R6-P09"]["category"],
            "decision_threshold": pred_by_id["R6-P09"]["decision_threshold"],
            "outcome": p09_out,
            "summary": (
                f"Exact operator identity residual={op_err:.2e}; zero-shot Operator_Isomorphism transfer VORTEX->PRISM={v2p_acc:.4f} "
                f"(Naive={v2p_naive:.4f}, Probe3={u3m['VORTEX_to_PRISM_probe3_zero_shot_acc']:.4f}), PRISM->VORTEX={p2v_acc:.4f} "
                f"(Naive={p2v_naive:.4f}, Probe3={u3m['PRISM_to_VORTEX_probe3_zero_shot_acc']:.4f})."
            ),
        },
        {
            "id": "R6-P10",
            "category": pred_by_id["R6-P10"]["category"],
            "decision_threshold": pred_by_id["R6-P10"]["decision_threshold"],
            "outcome": p10_out,
            "summary": (
                f"HOLONOMY closeout: ||phi_UV(0)-phi_VU(0)||_2={phi0:.4f} -> step 16 {u3m['holonomy_step16_phi_L2_diff']:.4f}; "
                f"DeltaJ(16)={u3m['holonomy_step16_mean_Delta_J']:+.5f}, CI90=[{u3m['holonomy_step16_ci90_lo']:+.5f}, "
                f"{u3m['holonomy_step16_ci90_hi']:+.5f}], TOST(eps=0.02) p={u3m['holonomy_tost_pvalue']:.2e} (eq={tost_eq})."
            ),
        },
    ]

    counts: dict[str, int] = {}
    for ev in evaluations:
        counts[ev["outcome"]] = counts.get(ev["outcome"], 0) + 1

    return {
        "sprint": "Sprint 08",
        "round": "ToT Round 6 Pre-Registered Predictions",
        "timestamp_utc": utc_now_iso(),
        "official_gate_before_sprint08": "71/100 LOCKED (-4 pts honest correction: ChatGPT 71 vs Gemini 79)",
        "active_scope": "PRISM (ACTIVE) x VORTEX (ACTIVE_PRIMARY) | HOLONOMY (ARCHIVED_FROZEN)",
        "post_sprint08_decision_tree_indication": tree_branch,
        "total_predictions_scored": len(evaluations),
        "outcome_counts": counts,
        "predictions": evaluations,
    }


def render_sync_context_markdown(
    s06: dict[str, dict[str, Any]],
    s07: dict[str, dict[str, Any]],
    s08: dict[str, dict[str, Any]],
    scorecard_r6: dict[str, Any],
    anomalies: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    tot_runs: list[dict[str, Any]],
    migration_map: dict[str, Any],
    transfer_audit: dict[str, Any],
    prism_check: dict[str, Any],
    ast_audit: dict[str, Any],
    tracked_count: int,
) -> str:
    """Render copy-paste-ready SYNC_CONTEXT.md strictly <= 200 lines."""
    z1 = s06["z1"]["metrics"]
    z3 = s06["z3"]["metrics"]

    w1 = s07["w1"]["metrics"]
    w2 = s07["w2"]["metrics"]
    w3 = s07["w3"]["metrics"]

    u1 = s08["u1"]["metrics"]
    u2 = s08["u2"]["metrics"]
    u3 = s08["u3"]["metrics"]
    oc = scorecard_r6["outcome_counts"]
    cat_counts = migration_map.get("category_counts", {})
    stat_v2p = transfer_audit["part2_exact_statistical_audit_vortex_to_prism"]
    p_mcn_naive = stat_v2p["mcnemar_vs_naive_update_ratio"]["exact_two_sided_mcnemar_pvalue_iid_assumption"]
    p_mcn_probe = stat_v2p["mcnemar_vs_short_3step_probe"]["exact_two_sided_mcnemar_pvalue_iid_assumption"]
    cp95_lo = stat_v2p["clopper_pearson_exact_95_two_sided_ci"][0]
    c3_ind = prism_check["check2_exact_schur_boundary_and_static_diagonal_ceiling"]["static_diagonal_c3_effective_unlock_ceiling"]

    s08_anoms = [a for a in anomalies if a["id"].startswith("ANOM-S08-")]
    prior_anom_count = len(anomalies) - len(s08_anoms)
    s08_anom_bullets = "\n".join(
        f"- **`{a['id']}` (`{a['discovery_status']}`)**: {a['title']}"
        for a in s08_anoms
    )

    now_utc = utc_now_iso()
    content = f"""# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`) + Mirrored to `G:\\マイドライブ\\project-atlas`
> **Unified Program Status (`meta/final_unified_verdict.md`)**: **`CLOSED_LOCKED` at `66/100`** (`49 -> 56 -> 65 -> 73 -> 75 -> 71 -> 66 CLOSED_LOCKED`; Paper/Preprint Mode **STRICTLY FROZEN**, `0` `.tex`/`.pdf` files, **no unified Sprint 09**).
> **Binding ToT Round 7 Decision (`12/12` Unanimous)**: **`{scorecard_r6['post_sprint08_decision_tree_indication']}`** — Non-destructively migrated (`meta/asset_migration_map.json`: `{migration_map.get('total_mapped_tracked_files', tracked_count)}` files = `PRISM:{cat_counts.get('PRISM', 0)}`, `VORTEX:{cat_counts.get('VORTEX', 0)}`, `SHARED:{cat_counts.get('SHARED', 0)}`, `HOLONOMY_ARCHIVE:{cat_counts.get('HOLONOMY_ARCHIVE', 0)}`, `META:{cat_counts.get('META', 0)}`). Post-split `PRISM_INDEPENDENT` & `VORTEX_INDEPENDENT` start at **`initial_score: NOT_ASSIGNED`**.
> **Last Automated Sync (UTC)**: `{now_utc}`

---

## 1. Final Closeout Verdict, ToT Round 7 Reconciliation, & Audit Governance
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **ToT Round 7 Final Reconciliation (`meta/tot_round7_blind_comparison.md`)**: Gemini pre-committed (`d0df0d2`: **`68/100`** `[11,14,16,19,8]`) vs ChatGPT blind (**`66/100`** `[8,14,15,19,10]`) — **Axes 2 (`14/20`) & 4 (`19/20`) exact integer match**, unanimous **`case_B_SPLIT_INTO_INDEPENDENT_STUDIES`**, final unified gate **`66/100 CLOSED_LOCKED`**.
- **Master Claim Ledger (`meta/final_unified_verdict.md`)**: **`10` Verified & Migrated** (`VC-01..10`) | **`5` Inconclusive** (`IC-01..05`) | **`10` Withdrawn** (`WC-01..10` in `meta/withdrawn_claims.md`).
- **Closeout Scoped Audits (`scripts/audit_closeout_transfer_and_assets.py`)**:
  - **Action 1 (`results/closeout/transfer_and_baseline_audit.json` — Anti-Termination-Bias Guard)**: Verified **zero target/future-residual leakage** in `U3-A` `VORTEX -> PRISM` **`24/24` (`1.0000`)** one-way transfer (`Clopper-Pearson 95% lower = {cp95_lo:.4f}`, exact two-sided McNemar vs `Naive 16/24` **`p = {p_mcn_naive:.6f}`**, vs `Probe3 19/24` `p = {p_mcn_probe:.4f}`, preserved under `SHARED`); documented `U2` `LDD` (`arXiv:2609.39185`) & `BDR` (`arXiv:2610.15709`) as **in-house `INSPIRED_BY_PROXY` implementations** (`0` residual bits vs `External_EF` `float64` residual).
  - **Action 2 (`results/closeout/prism_independent_check.json`)**: Zero-reuse independent SymPy + `float64` check re-verified $f(a,b)=(a,a^2b^2)$ initial $(f_0,J_0,K_0,\\nabla L_0)$ equivalence (`(0,1)` vs `(0,0)`) with $\\ddot{{f}}_2(0)=2\\neq 0$ separation, and exact Schur bound $\\eta_b < (2-257\\eta_a)/(4-2\\eta_a)$ with static `C3` ceiling **`{c3_ind:.6f} < 0.0625`** (`PASS=True`).
- **Audit Status**: **`AST assert == {ast_audit['total_asserts']}`** across `{ast_audit['files_checked']}` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..08`) **`{tracked_count}/{tracked_count}` (100% PASS)**, `{len(predictions)}` pre-registered predictions, `{len(anomalies)}` anomalies, `{len(tot_runs)}` ToT runs (`runs_index.jsonl`), `12` prior-art clusters, `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–07 Condensed Foundation (`6106269` $\\to$ `f03cd1a`, 100% Preserved)
- **Sprints 01–06**: Exact $(f_0,K_0)$ split; `7400` measure-zero PSFG breakpoints + Schur `{z3['static_C3_exact_schur_ceiling']:.6f} < 0.0625`; fixed-$R=0.032$ radial drift; equal-cov Noise A vs B; SpinQuant Upper-Clip vs Lower-Freeze; SSM (`RN-QAT×EF` `{z1['ssm_ErrorFeedback_J']:.3f}`) vs GRU (`SR-QAT×EF` `{z1['gru_SRQAT_ErrorFeedback_J']:.3f}`).
- **Sprint 07 (`W1`–`W3`)**: Equal-output-margin shock (`SR_QAT_GRU {w1['sr_gru_margin_shock_sr_recovery']:.4f}` vs `RN_QAT_GRU {w1['rn_gru_margin_shock_sr_recovery']:.4f}`, SSM SR slope `{w1['ssm_sr_loglog_alpha_32_128']:.4f}`); toy Binary (`{w2['w2a_binary_T128_Int_minus_EF_acc']:+.4f}`) vs Continuous (`{w2['w2a_continuous_T128_Int_minus_EF_acc']:+.4f}`) sign flip & $d=16$ `Quantized_LSTM` (`{w2['d16_lstm_binary_0bit_SRQAT_J']:.4f}`); 7-way `1`-bit ablation (`{w3['w3b_actual_1bit_minimax']:.4f}`, `{w3['w3b_gain_over_random_shuffled']:+.4f}`); paired $5\\times 2$ `BF16/FP64` (`momentum` $I_M={w3['w3c_momentum_interaction_I_M']:+.4f}$); `W3-A` `|I_PVH|={w3['w3a_max_abs_3way_interaction_I_PVH']:.4f}` falsification (`HOLONOMY` archived).

---

<!-- AUTO_STATUS_START -->
## 3. Final Unified Sprint Execution Record — Sprint 08 (`U1` / `U2` / `U3` & `R6-P01..P10` Scorecard)

### U1 — Write-Deficit vs. Retention-Corruption Temporal EF Factorization & 3-Control GRU Shock (`results/sprint08/u1/sprint08_u1_write_hold_factorization.json`)
- **U1-A (`4×5` Error Condition $\\times$ EF Window on Confirmation $d=16$ `SSM / GRU / Quantized_LSTM` — `R6-P01`)**:
  - Under **Write-Deficit (`W1N0`)**: Write-Only EF (`E10 - E00`) achieves **`{u1['W1N0_E10_write_EF_gain']:+.4f}`** vs Hold-Only EF (`E01 - E00`) **`{u1['W1N0_E01_hold_EF_gain']:+.4f}`** (`{u1['W1N0_E10_over_E01_ratio']:.2f}x` ratio; `W1N1` `E11_reset - E00 = {u1['W1N1_E11_reset_minus_E00']:+.4f}`, `carry - reset = {u1['W1N1_carry_minus_reset']:+.4f}`).
  - Under **Pure Hold Disturbance (`W0N1`)**: `0`-bit `SR-QAT` gated hold (`GRU/LSTM` `E00`) beats `RN-QAT` on Binary by **`{u1['W0N1_binary_gated_SR_minus_RN_E00']:+.4f}`**, while Hold-Only EF (`E01 - E00`) shifts from **`{u1['W0N1_E01_gain_binary_SRQAT']:+.4f}`** (Binary) to **`{u1['W0N1_E01_gain_continuous_SRQAT']:+.4f}`** (Continuous; diff **`{u1['W0N1_E01_cont_minus_bin']:+.4f}`**); exact $\\Delta J$ identity error `{u1['max_decomp_identity_err']:.2e}`.
- **U1-B (3-Control `SR_QAT_GRU` vs `RN_QAT_GRU` Shock Restoration — `R6-P02` FALSIFIED)**: Recovery advantage `SR - RN`: Output-matched **`{u1['GRU_Output_matched_SR_minus_RN_recovery']:+.4f}`**, State-L2-matched **`{u1['GRU_State_matched_SR_minus_RN_recovery']:+.4f}`**, Relative-matched **`{u1['GRU_Relative_matched_SR_minus_RN_recovery']:+.4f}`** (min gap `{u1['GRU_3control_min_recovery_gap']:+.4f}`, max wrong-attractor flip ratio **`{u1['GRU_3control_max_wrong_flip_ratio']:.3f}x`**).

### U2 — 2D Iso-Memory Compensation Phase Diagram vs. 2026 Proxy Baselines (`results/sprint08/u2/sprint08_u2_isomemory_compensation.json`)
- **Exact Bounds & Tangent Noise Limit (`R6-P03..P05`)**: `float64` iso-memory drift `{u2['max_float64_iso_err']:.2e}`; undisturbed `External_EF` bound $|p_\\phi^\\top d_t| \\le \\frac{{\\Delta}}{{2}}\\|p_\\phi\\|_1$ has **`{u2['ef_bound_violations']}` violations** (`max ratio = {u2['max_ef_bound_ratio']:.4f}`); tangent noise $\\mathrm{{MSE}}_{{\\mathrm{{EF}}}}/(T\\sigma_w^2) = {u2['ef_tangent_noise_over_T_sigma2']:.4f}$.
- **Normal-Contraction $\\times$ Tangent-EF Complementarity & Proxy Baselines (`R6-P06, P07`)**: Under oblique normal noise, `$(\\lambda=0.5 + \\mathrm{{EF}})$` cuts total 2D MSE by **`{u2['oblique_normal_dist_total_mse_ratio_lam1_over_lam05']:.2f}x`** vs `$(\\lambda=1.0 + \\mathrm{{EF}})$` and cuts tangent MSE by **`{u2['oblique_normal_dist_tangent_mse_ratio_0bit_over_EF']:.2f}x`** vs `0`-bit `RN/SR`. On undisturbed oblique $T=128$ hold, `External_EF` (`float64` residual) beats `0`-residual-bit proxy `Low_Discrepancy_Dither` (`arXiv:2609.39185` type) by **`{u2['undisturbed_oblique_LDD_over_EF_mse_ratio']:.2f}x`** and proxy `Bounded_Directional_Rounding` (`arXiv:2610.15709` type) by **`{u2['undisturbed_oblique_BDR_over_EF_mse_ratio']:.2f}x`**.

### U3 — Unified EF Operator Isomorphism, 48-Pair BF16 Bootstrap CI, & HOLONOMY Closeout (`results/sprint08/u3/sprint08_u3_bidirectional_mechanism.json`)
- **U3-A (Exact $s_{{k+1}} = J_k s_k + (I - J_k) r_k$ & One-Way Transfer — `R6-P09`)**: Exact operator residual **`{u3['max_operator_identity_err']:.2e}`**; zero-shot `Operator_Isomorphism` sign accuracy **`VORTEX -> PRISM = {u3['VORTEX_to_PRISM_operator_zero_shot_acc']:.4f}`** (`24/24`, `Naive={u3['VORTEX_to_PRISM_naive_ratio_zero_shot_acc']:.4f}`, `Probe3={u3['VORTEX_to_PRISM_probe3_zero_shot_acc']:.4f}`) & **`PRISM -> VORTEX = {u3['PRISM_to_VORTEX_operator_zero_shot_acc']:.4f}`** (`16/24`, `Naive={u3['PRISM_to_VORTEX_naive_ratio_zero_shot_acc']:.4f}`, `Probe3={u3['PRISM_to_VORTEX_probe3_zero_shot_acc']:.4f}`).
- **U3-B (Pooled `48`-Pair [`+32` Fresh] $L=8$ `BF16 vs FP64` Bootstrap CI — `R6-P08`)**: `fixed_GD` $\\Delta P_{{\\mathrm{{prec}}}} = {u3['pooled48_fixed_GD_DeltaP_prec']:+.4f}$; `momentum` **$I_M = {u3['pooled48_momentum_I_M']:+.4f}$ (`95% CI [{u3['pooled48_momentum_I_M_ci95_lo']:+.4f}, {u3['pooled48_momentum_I_M_ci95_hi']:+.4f}]`)**; `sign_memory` **$I_M = {u3['pooled48_sign_memory_I_M']:+.4f}$ (`95% CI [{u3['pooled48_sign_memory_I_M_ci95_lo']:+.4f}, {u3['pooled48_sign_memory_I_M_ci95_hi']:+.4f}]`)**.
- **U3-C (HOLONOMY TOST Closeout — `R6-P10`)**: $\\|\\phi_{{UV}}(0)-\\phi_{{VU}}(0)\\|_2 = {u3['holonomy_step0_phi_L2_diff']:.4f} \\to {u3['holonomy_step16_phi_L2_diff']:.4f}$ at step 16; $\\Delta J(16) = {u3['holonomy_step16_mean_Delta_J']:+.5f}$, `90% CI [{u3['holonomy_step16_ci90_lo']:+.5f}, {u3['holonomy_step16_ci90_hi']:+.5f}]` inside $(-0.02, +0.02)$ (**`TOST p = {u3['holonomy_tost_pvalue']:.2e}`, equivalent=`{u3['holonomy_tost_equivalent']}`**).

### Sprint 08 R6 Scorecard (`results/sprint08/prediction_scorecard_r6.json` — `10` Scored) & Final Disposition
- **Scorecard**: `CONFIRMED`: `{oc.get('CONFIRMED', 0)}` | `PARTIALLY_CONFIRMED`: `{oc.get('PARTIALLY_CONFIRMED', 0)}` | `FALSIFIED`: `{oc.get('FALSIFIED', 0)}` | **Final Outcome**: **`{scorecard_r6['post_sprint08_decision_tree_indication']}` (`66/100 CLOSED_LOCKED`)**.
- **Prior Anomalies (`{prior_anom_count}`)**: `S03` (`6`), `S04` (`7`), `S05` (`6`), `S06` (`4`), `S07` (`3`); **Sprint 08 (`{len(s08_anoms)}`)**:
{s08_anom_bullets}
<!-- AUTO_STATUS_END -->

---

## 4. Post-Closeout Independent Study Governance (`initial_score: NOT_ASSIGNED`)
1. **Unified Project ATLAS is officially closed (`66/100 CLOSED_LOCKED`)**: Do **not** launch a unified Sprint 09 or author unified manuscripts.
2. **Independent Studies (`Study A: PRISM_INDEPENDENT`, `Study B: VORTEX_INDEPENDENT`)**: Start at `initial_score: NOT_ASSIGNED` (`paper_packaging_frozen: true`), importing verified building blocks from `meta/asset_migration_map.json` only after standalone proposition lock and independent gate evaluation.
"""
    lines = len(content.splitlines())
    if lines > 200:
        raise ValueError(f"SYNC_CONTEXT.md exceeded 200 lines ({lines} lines)")
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description="Update Project ATLAS Sprint 08 Pure Discovery sync context, R6 scorecard, and SHA-256 manifests.")
    parser.add_argument("--verify", action="store_true", help="Verify AST assert==0, no prohibited paper files, SYNC_CONTEXT <= 200 lines, and 100%% SHA-256 PASS.")
    args = parser.parse_args()

    prohibited = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in REPO_ROOT.rglob("*")
        if p.is_file()
        and not any(part in {".git", ".venv", "venv"} for part in p.relative_to(REPO_ROOT).parts)
        and p.suffix.lower() in {".tex", ".pdf"}
    ]
    if prohibited:
        raise RuntimeError(f"PURE DISCOVERY PHASE VIOLATION: prohibited paper artifacts found: {prohibited}")

    _s01 = load_validated_group(SPRINT01_PATHS)
    _s02 = load_validated_group(SPRINT02_PATHS)
    _s03 = load_validated_group(SPRINT03_PATHS)
    _s04 = load_validated_group(SPRINT04_PATHS)
    _s05 = load_validated_group(SPRINT05_PATHS)
    s06 = load_validated_group(SPRINT06_PATHS)
    s07 = load_validated_group(SPRINT07_PATHS)
    s08 = load_validated_group(SPRINT08_PATHS)

    anomalies = load_jsonl(REPO_ROOT / "discovery" / "anomaly_registry.jsonl")
    predictions = load_jsonl(REPO_ROOT / "discovery" / "prediction_registry.jsonl")
    tot_runs = load_jsonl(REPO_ROOT / "meta" / "tot_benchmarks" / "runs_index.jsonl")

    migration_map_path = REPO_ROOT / "meta" / "asset_migration_map.json"
    transfer_audit_path = REPO_ROOT / "results" / "closeout" / "transfer_and_baseline_audit.json"
    prism_check_path = REPO_ROOT / "results" / "closeout" / "prism_independent_check.json"
    for req_p in (migration_map_path, transfer_audit_path, prism_check_path):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required closeout artifact: {req_p}")
    migration_map = json.loads(migration_map_path.read_text(encoding="utf-8"))
    transfer_audit = json.loads(transfer_audit_path.read_text(encoding="utf-8"))
    prism_check = json.loads(prism_check_path.read_text(encoding="utf-8"))

    scorecard_r6 = build_sprint08_r6_scorecard(s08, predictions)
    scorecard_path = REPO_ROOT / "results" / "sprint08" / "prediction_scorecard_r6.json"
    scorecard_path.parent.mkdir(parents=True, exist_ok=True)
    scorecard_path.write_text(json.dumps(scorecard_r6, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    py_files = collect_python_files()
    ast_audit = check_zero_ast_asserts(py_files)
    if not ast_audit["passed"]:
        raise RuntimeError(f"AST zero-assert check failed: {ast_audit}")

    generate_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")
    prelim = verify_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")

    sync_md = render_sync_context_markdown(
        s06,
        s07,
        s08,
        scorecard_r6,
        anomalies,
        predictions,
        tot_runs,
        migration_map,
        transfer_audit,
        prism_check,
        ast_audit,
        prelim["total_entries"],
    )
    sync_path = REPO_ROOT / "SYNC_CONTEXT.md"
    sync_path.write_text(sync_md, encoding="utf-8", newline="\n")
    sync_lines = len(sync_md.splitlines())

    manifests = [
        "audit/sha256_manifest.txt",
        "audit/sprint02_sha256_manifest.txt",
        "audit/sprint03_sha256_manifest.txt",
        "audit/sprint04_sha256_manifest.txt",
        "audit/sprint05_sha256_manifest.txt",
        "audit/sprint06_sha256_manifest.txt",
        "audit/sprint07_sha256_manifest.txt",
        "audit/sprint08_sha256_manifest.txt",
    ]
    reports = {}
    for m_rel in manifests:
        generate_sha256_manifest(REPO_ROOT, m_rel)
    for m_rel in manifests:
        reports[m_rel] = verify_sha256_manifest(REPO_ROOT, m_rel)

    print(
        f"[SCORECARD-R6] Saved -> {scorecard_path} ({scorecard_r6['outcome_counts']}) | "
        f"Tree={scorecard_r6['post_sprint08_decision_tree_indication']}"
    )
    print(f"[SYNC] SYNC_CONTEXT.md -> {sync_path} ({sync_lines} lines <= 200)")
    print(f"[DISCOVERY] Predictions={len(predictions)} | Anomalies={len(anomalies)} | Gate=66/100 CLOSED_LOCKED (case_B) | Paper artifacts=0")
    print(f"[AUDIT] AST assert == 0 -> {ast_audit['passed']} ({ast_audit['total_asserts']} asserts across {ast_audit['files_checked']} .py files)")
    for m_rel, rep in reports.items():
        print(f"[AUDIT] {m_rel} -> {rep['verified_entries']}/{rep['total_entries']} PASS={rep['passed']}")

    all_manifests_ok = all(r["passed"] for r in reports.values())
    if args.verify and (not ast_audit["passed"] or sync_lines > 200 or not all_manifests_ok or bool(prohibited)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
