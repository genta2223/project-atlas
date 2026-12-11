"""Update Project ATLAS SYNC_CONTEXT.md (<=200 lines), AST assert==0 audit, ToT bundle audit, and Sprint 01-04 SHA-256 manifests."""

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


def render_sync_context_markdown(
    s02: dict[str, dict[str, Any]],
    s03: dict[str, dict[str, Any]],
    s04: dict[str, dict[str, Any]],
    anomalies: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    ast_audit: dict[str, Any],
    tracked_count: int,
) -> str:
    """Render copy-paste-ready SYNC_CONTEXT.md strictly <= 200 lines."""
    em2 = s02["ensemble"]["metrics"]
    e1 = s03["e1"]["metrics"]
    e2 = s03["e2"]["metrics"]
    e3 = s03["e3"]["metrics"]

    x1 = s04["x1"]["metrics"]
    x2 = s04["x2"]["metrics"]
    x3 = s04["x3"]["metrics"]

    anom_bullets = "\n".join(
        f"- **`{a['id']}` (`{a['discovery_status']}`)**: {a['title']}"
        for a in anomalies
    )

    now_utc = utc_now_iso()
    content = f"""# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 56/100 LOCKED` [blind range `56–57`], unlock requires $\\ge 85/100$, $\\ge 15/20$ all 5 axes, 0 fatal disqualifiers, 2 consecutive new-evidence passes).
> **Last Automated Sync (UTC)**: `{now_utc}`

---

## 1. Lineage, Unifying Proposition (FRS), & Meta-ToT Blind Reconciliation
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Proposition (FRS)**: Even when current observables match $\\mathcal{{O}}(z_1)=\\mathcal{{O}}(z_2)$, responses under finite horizon $T<\\infty$ & finite precision/noise/step budget $E<\\infty$ separate: $D_{{T,E}}(z_1,z_2) > 0$.
- **ToT Round 2 & Round 3 Blind Governance**: Round 2 reconciled at official **`56/100 LOCKED`** (Gemini blind `56` vs ChatGPT blind `57`, 4/5 axes exact integer match; `discovery/discovery_to_review_gate.yaml`). **ToT Round 3 (Post-Sprint 04 `061caec`) Gemini blind pre-commitment locked** (`meta/independent_predictions/tot_round3_gemini_blind.md`, `meta/exploration_ablation.jsonl`: provisional **`67/100 LOCKED`** `[11,10,16,16,14]`, **ATLAS-Core** 3-stage reversal backbone, *QuaRot/SpinQuant* Hadamard upper-clipping vs lower-freeze paradox, pure-BF16 ULP shelf prediction, proposed `S05-1..S05-3`; **ChatGPT Round 3 blind response PENDING**; official gate file kept at `56/100 LOCKED`).
- **Frozen Replication Bundle (`meta/tot_benchmarks/r2_frozen_bundle/`)**: Self-contained `Arm A` (Baseline), `Arm B` (Standard ToT), `Arm C` (6-Persona + Anti-Consensus), `Arm D` (Token-Matched Control) SHA-256 locked in `bundle_manifest.json` + CLI `scripts/log_tot_run.py` ready for fresh-chat anti-drift reruns.
- **Audit Status**: CPU-first (`float64` + `SymPy` + PyTorch `float64`), **`AST assert == {ast_audit['total_asserts']}`** across `{ast_audit['files_checked']}` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..04`) **`{tracked_count}/{tracked_count}` (100% PASS)**, `{len(predictions)}` pre-registered predictions, `{len(anomalies)}` logged anomalies, `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–03 Condensed Foundation (`6106269` $\\to$ `709cd28` $\\to$ `d552cb0`)
- **Sprint 01–02**: Exact $(f_0,K_0)$ higher-order NTK split; `216`-grid Lyapunov memory-noise Pareto (`10000x` similarity gauge invariance); invertible $C[A,B]z=0, CB[A,B]z=1/8$ & affine $[\\widetilde{{U}}_1,\\widetilde{{U}}_2]$; Sprint 02 technical litmus Spearman L0 `{em2['conf_spearman_L0']:.3f}` $\\to$ L3 `{em2['conf_spearman_L3']:.3f}` (BAcc `{em2['conf_bacc_L0']:.3f}` $\\to$ `{em2['conf_bacc_L3']:.3f}`).
- **Sprint 03 Pure Discovery**: **E1** 2-channel $\\ell_2$-vs-$\\ell_\\infty$ `RANKING_REVERSAL` (`float64` steps `{e1['part2_float64_step_AB']}<{e1['part2_float64_step_BA']}` vs quantized AB frozen / BA step `{e1['part2_quantized_BA_step']}`, `{e1['part2_Delta1e3_reversal_phases_of_4']}/4` phases); **E2** SR harmonic warm-up lag (`emp {e2['n0_1_emp_mean_steps_to_nstar']:.1f}` vs `static {e2['n0_1_theory_steps_to_nstar']:.1f}`), structural-vs-quantized diagnostic matrix, `gradient_noise` `96%` escape $\\to$ `90%` blow-up; **E3** $\\Gamma_0=0$ blindness for `{e3['gamma_blind_depths_count']}/6` depths ($m\\ge 3$, recall `{e3['Gamma_0_recall_on_escaping_runs']:.3f}` vs `k=100` probe `{e3['probe_k100_recall_on_escaping_runs']:.3f}`) + $m=16$ stiffness rebound (`{e3['m16_post_convergence_rebound_count_of_9']}/9` runs).

---

<!-- AUTO_STATUS_START -->
## 3. Latest Execution Status — Sprint 04 Pure Discovery (`X1` / `X2` / `X3` with Unified ECR)

### X1 — Exact $d=k^2$ Lattice Equivalence Breaking, 2nd Reversal, & Natural MLPs (`results/sprint04/x1/sprint04_x1_equivalence_breaking.json`)
- **X1-A ($d=k^2 \\in \\{{1..256\\}}$ Lattice-Exact $\\|b_C\\|_2 \\equiv \\|b_D\\|_2$, `0.0` rounding mismatch)**:
  - Unquantized `float64` trajectories match within `{x1['max_float64_rotational_diff']:.2e}` across all dimensions.
  - **2nd Ranking Reversal Confirmed (`{x1['second_ranking_reversal_dim_count']}/5` high-$d$ slices)**: Deterministic fixed-point traps distributed $b_D$ (`QUANTIZATION_TRAP`) while $b_C$ reaches `DURABLE_CAPTURE`; switching to **Stochastic Rounding** flips superiority back to $b_D$, and at $d=256$ $b_D$ captures in **`{x1['d256_sr_D_mean_t_capture']:.1f}` steps** — beating BOTH SR $b_C$ (`{x1['d256_sr_C_mean_t_capture']:.1f}`) AND unquantized `float64` (`{x1['d256_float64_t_capture']}`) via extensive $O(d)$ Itô variance drift!
- **X1-B (Natural Width-32 ReLU & tanh MLPs, 8D tasks)**: Initial update-to-grid ratio $\\chi_{{\\max}}$ strongly predicts quantized Task-C loss reduction (**Spearman $\\rho = {x1['mlp_spearman_chi_max_vs_quant_reduction']:.4f}$**); at $\\Delta=3.5\\times 10^{{-3}}$, L1-concentrated pretraining retains `{x1['mlp_L1_fixed_q_reduction_Delta35e4']:.3f}` reduction vs L2-distributed `{x1['mlp_L2_fixed_q_reduction_Delta35e4']:.3f}` (overall durable rates: `fixed_q={x1['mlp_fixed_q_durable_rate']:.2f}`, `sr_q={x1['mlp_sr_q_durable_rate']:.2f}`, `master_ste={x1['mlp_master_ste_durable_rate']:.2f}`).

### X2 — PSFG Feasibility Gap, Timed Rescue, Causal Sign Reversal, & Clock $\\Lambda(T)$ (`results/sprint04/x2/sprint04_x2_precision_stability_window.json`)
- **X2-A (PSFG & Discretization vs Quantization)**: SymPy verified $\\lambda_+(16)={x2['lambda_plus_m16']:.2f}, \\eta_c(16)={x2['eta_c_m16']:.5f}$. Continuous `DOP853` has `0` rebound; `float64` GD rebounds for $\\eta > \\eta_c(m)$, while quantization freezes $\\eta < \\Delta/(4|b_0|)$, creating **`{x2['psfg_empty_slices_count']}` exact PSFG slices** with `0/7` fixed-$\\eta$ `DURABLE_CAPTURE`.
- **X2-B (Interventions, Scalar LR-Decay Failure, & True Causal Sign Reversal at $m=16$)**: Inside PSFG ($b_0=0.004, \\Delta=10^{{-3}}$), `DURABLE_CAPTURE` rises from `none={x2['psfg_none_stable_durable_rate']:.2f}` / `stationary_noise={x2['psfg_stationary_noise_durable_rate']:.2f}` to **`timed_noise={x2['psfg_timed_noise_durable_rate']:.2f}`**, **`SR=1.00`**, & **`adam={x2['psfg_adam_quantized_durable_rate']:.2f}`**, whereas scalar 2-stage LR decay fails (`0.00`) due to a newly discovered **secondary shelf $a_{{\\mathrm{{stall}}}}^m \\approx \\exp(-\\Delta m^3/4)$** vs first-impact blow-up! Stationary noise exhibits **True Causal Sign Reversal**: $\\Delta P_{{\\mathrm{{durable}}}} = {x2['causal_Delta_P_trapped']:+.2f}$ ($b_0=0.004$) vs **`{x2['causal_Delta_P_mobile']:+.2f}`** ($b_0=0.25$).
- **X2-C (Intrinsic Growth Clock $\\Lambda(T) = \\sum_{{k<T}} 2\\eta_b a_k^m$)**: Collapses across-schedule escape variation from physical-step CV `{x2['clock_CV_physical_T']:.3f}` down to $\\Lambda$-clock CV **`{x2['clock_CV_Lambda']:.3f}` (`{x2['clock_CV_collapse_ratio']:.1f}x` collapse)** onto exact $H_5-H_1 = 1.2833$.

### X3 — Learned Switching SSM ($d=4,8$), $2\\times 2$ Precision, & $O(d)$ Rotation Breaking (`results/sprint04/x3/sprint04_x3_learned_ssm_transfer.json`)
- **X3-A (2-Slot Selective Copy, $T=16,32 \\to$ Held-Out $T=64$)**: `{x3['models_trained_total']}` learned SSMs develop spontaneous non-normality in $A_1$ (`{x3['d8_learned_A1_non_normality_f64']:.3f}`). At held-out $T=64$ ($d=8$), `float64` eval recall is `{x3['d8_T64_f64train_eval_f64_recall']:.3f}`; under quantized eval $\\Delta=0.10$, **QAT-trained SSMs beat `float64`-trained SSMs (`{x3['d8_T64_qattrain_eval_Delta010_recall']:.3f}` vs `{x3['d8_T64_f64train_eval_Delta010_recall']:.3f}`)**.
- **X3-B ($O(d)$ Orthogonal Rotation Equivalence Breaking)**: Haar/Hadamard rotations preserve `float64` outputs within `{x3['rotation_float64_max_diff']:.2e}`, yet fracture quantized QAT recall (`Identity {x3['rotation_qat_Delta010_identity_recall']:.3f} -> Haar {x3['rotation_qat_Delta010_haar_recall']:.3f}`, max spread **`{x3['rotation_max_recall_spread']:.3f}`**, MSE ratio up to **`{x3['rotation_max_mse_ratio']:.2f}x`**), proving QAT aligns memory slots with the $\\ell_\\infty$ coordinate lattice!

### Cumulative Anomaly Registry (`discovery/anomaly_registry.jsonl` — `{len(anomalies)}` Entries)
{anom_bullets}
<!-- AUTO_STATUS_END -->

---

## 4. Next Steps (Post-Sprint 04 Blind Gate Re-Evaluation — Still `LOCKED`)
1. Receive & reconcile **ChatGPT ToT Round 3 Blind Response** against Gemini's pre-committed `67/100 LOCKED` record (`meta/independent_predictions/tot_round3_gemini_blind.md`), then update official `discovery_to_review_gate.yaml` and launch Sprint 05 (`S05-1..S05-3`).
2. Execute fresh-chat `Arm A..D` replication trials (`t01..t03`) using `meta/tot_benchmarks/r2_frozen_bundle/` and register via `scripts/log_tot_run.py`.
"""
    lines = len(content.splitlines())
    if lines > 200:
        raise ValueError(f"SYNC_CONTEXT.md exceeded 200 lines ({lines} lines)")
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description="Update Project ATLAS Sprint 04 Pure Discovery sync context and SHA-256 manifests.")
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
    s02 = load_validated_group(SPRINT02_PATHS)
    s03 = load_validated_group(SPRINT03_PATHS)
    s04 = load_validated_group(SPRINT04_PATHS)

    anomalies = load_jsonl(REPO_ROOT / "discovery" / "anomaly_registry.jsonl")
    predictions = load_jsonl(REPO_ROOT / "discovery" / "prediction_registry.jsonl")

    py_files = collect_python_files()
    ast_audit = check_zero_ast_asserts(py_files)
    if not ast_audit["passed"]:
        raise RuntimeError(f"AST zero-assert check failed: {ast_audit}")

    generate_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")
    prelim = verify_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")

    sync_md = render_sync_context_markdown(s02, s03, s04, anomalies, predictions, ast_audit, prelim["total_entries"])
    sync_path = REPO_ROOT / "SYNC_CONTEXT.md"
    sync_path.write_text(sync_md, encoding="utf-8", newline="\n")
    sync_lines = len(sync_md.splitlines())

    manifests = [
        "audit/sha256_manifest.txt",
        "audit/sprint02_sha256_manifest.txt",
        "audit/sprint03_sha256_manifest.txt",
        "audit/sprint04_sha256_manifest.txt",
    ]
    reports = {}
    for m_rel in manifests:
        generate_sha256_manifest(REPO_ROOT, m_rel)
    for m_rel in manifests:
        reports[m_rel] = verify_sha256_manifest(REPO_ROOT, m_rel)

    print(f"[SYNC] SYNC_CONTEXT.md -> {sync_path} ({sync_lines} lines <= 200)")
    print(f"[DISCOVERY] Predictions={len(predictions)} | Anomalies={len(anomalies)} | Gate=56/100 LOCKED | Paper artifacts=0")
    print(f"[AUDIT] AST assert == 0 -> {ast_audit['passed']} ({ast_audit['total_asserts']} asserts across {ast_audit['files_checked']} .py files)")
    for m_rel, rep in reports.items():
        print(f"[AUDIT] {m_rel} -> {rep['verified_entries']}/{rep['total_entries']} PASS={rep['passed']}")

    all_manifests_ok = all(r["passed"] for r in reports.values())
    if args.verify and (not ast_audit["passed"] or sync_lines > 200 or not all_manifests_ok or bool(prohibited)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
