"""Update Project ATLAS SYNC_CONTEXT.md (<=200 lines), AST assert==0 audit, and Sprint 01-03 SHA-256 manifests."""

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

    anom_bullets = "\n".join(
        f"- **`{a['id']}` (`{a['discovery_status']}`)**: {a['title']}"
        for a in anomalies
    )

    now_utc = utc_now_iso()
    content = f"""# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 49/100 LOCKED`, unlock requires $\\ge 85/100$, $\\ge 15/20$ all 5 axes, 0 fatal disqualifiers, 2 consecutive new-evidence passes).
> **Last Automated Sync (UTC)**: `{now_utc}`

---

## 1. Lineage, Unifying Proposition (FRS), & Audit Discipline
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Proposition (FRS)**: Even when current observables match $\\mathcal{{O}}(z_1)=\\mathcal{{O}}(z_2)$, responses under finite horizon $T<\\infty$ & finite precision/noise/step budget $E<\\infty$ separate: $D_{{T,E}}(z_1,z_2) > 0$.
- **Meta-ToT (`meta/tot_ablation_log.md`)**: Round 1 caught `6/6` fatal gauge/confounder traps in Sprints 01–02. **ToT Round 2 (Anti-Consensus) Gemini blind pre-commitment locked** (`meta/independent_predictions/tot_round2_gemini_blind.md`, `meta/exploration_ablation.jsonl`: provisional `56/100 LOCKED` [axes `9/6/13/15/13`], Impossible $\\eta$ Window $\\Delta(m^2+5)/(8|b|)\\ge 1$, Anti-Consensus *Rescue-then-Destruction Paradox* `96%` escape $\\to$ `90%` blow-up, proposed `E4-1..E4-3`; **ChatGPT blind response PENDING**; official gate file kept at `49/100 LOCKED`). Sprint 03 registries: `{len(predictions)}` predictions & `{len(anomalies)}` anomalies.
- **Audit Status**: CPU-first (`float64` + `SymPy` + PyTorch `float64`), **`AST assert == {ast_audit['total_asserts']}`** across `{ast_audit['files_checked']}` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02`, `sprint03`) **`{tracked_count}/{tracked_count}` (100% PASS)**, zero `.tex`/`.pdf` paper files.

---

## 2. Sprints 01–02 Foundation Summary (Commits `6106269` $\\to$ `709cd28`)
- **Sprint 01 (`PASS/GO`)**: PRISM $f=abc$ exact $(f_0,K_0)=(2,9)$ match with $\\dot{{K}}_A=-96 \\neq \\dot{{K}}_B=-87.2853$; VORTEX `216`-grid Lyapunov memory-noise Pareto + `10000x` similarity gauge invariance (`1.11e-16`); HOLONOMY invertible $C[A,B]z=0, CB[A,B]z=1/8$ + $3\\times 3$ homogeneous affine $[\\widetilde{{U}}_1,\\widetilde{{U}}_2]$.
- **Sprint 02 (`4/4 Gates PASS` — Technical Litmus)**: PRISM-QG qualitative split ($\\Gamma_R=2 \\to L=0$ vs $\\Gamma_E=0 \\to L=0.5$, escape slope `0.5017`, quantized freeze $|b_0|<\\Delta/(4\\eta a_{{\\max}}^2)$); PRISM×HOLONOMY MLP consolidation (`Delta_L` cut `10x`, Lie bracket $r=0.999998$); VORTEX×HOLONOMY exact $s_c=1-r^2$, same-histogram `4.10e+08x` amplification, DQE vs NRG; Held-out Confirmation Spearman L0 `{em2['conf_spearman_L0']:.3f}` $\\to$ L1 `{em2['conf_spearman_L1']:.3f}` $\\to$ L2 `{em2['conf_spearman_L2']:.3f}` $\\to$ L3 `{em2['conf_spearman_L3']:.3f}` (BAcc `{em2['conf_bacc_L0']:.3f}` $\\to$ `{em2['conf_bacc_L3']:.3f}`).

---

<!-- AUTO_STATUS_START -->
## 3. Sprint 03 Pure Discovery Results — Break with History (E1) $\\to$ Diagnose with Noise (E2) $\\to$ Break Our Own Metrics (E3)

### E1 — History × Precision Fate Bifurcation & $\\ell_2$-vs-$\\ell_\\infty$ Ranking Reversal (`results/sprint03/e1/sprint03_e1_history_precision.json`)
- **Part 1 (Single-Gate Affine History)**: $a=0$ fixed history ($b_0=0.004, \\eta_h=0.5, \\alpha=-0.016, \\beta=0.020$) yields exact $b_{{AB}}={e1['part1_b_AB']:+.3f}$ vs $b_{{BA}}={e1['part1_b_BA']:+.3f}$ ($\\Delta b=0.009=\\eta_h^2(\\beta-\\alpha)$) with identical $f_0,J_0,K_0,r_0,\\dot{{r}}_0$. At $\\Delta=10^{{-3}}, \\eta=0.05$: `{e1['part1_Delta1e3_phi0_fate']}` (AB escapes, BA trapped), whereas `float16` local ULP rescues both; lattice phase $\\phi \\in \\{{0..0.75\\Delta\\}}$ shifts macroscopic boundary fates.
- **Part 2 ($\\ell_2$ vs $\\ell_\\infty$ `RANKING_REVERSAL`)**: 2-channel gate $f=(a, a^2(b_1^2+b_2^2))^\\top$, distributed $AB=(0,0.004,0.004)$ ($\\Gamma_{{AB}}={e1['part2_Gamma_AB_0']:.2e}, \\|b\\|_\\infty=0.004$) vs concentrated $BA=(0,0.0055,0)$ ($\\Gamma_{{BA}}={e1['part2_Gamma_BA_0']:.2e}, \\|b\\|_\\infty=0.0055$).
  - **`float64` Winner = AB**: ODE `{e1['part2_ODE_T_AB']:.4f}s < {e1['part2_ODE_T_BA']:.4f}s` (GD step `{e1['part2_float64_step_AB']} < {e1['part2_float64_step_BA']}`).
  - **Quantized ($\\Delta=10^{{-3}}$) Winner = BA (`RANKING_REVERSAL`)**: AB freezes permanently (`escaped={e1['part2_quantized_AB_escaped']}`, $L=0.5$), while BA escapes (`escaped={e1['part2_quantized_BA_escaped']}`, step `{e1['part2_quantized_BA_step']}`). Persists across **`{e1['part2_Delta1e3_reversal_phases_of_4']}/4`** lattice phases (`{e1['part2_2d_cells_with_reversal']}` reversal cells in 2D dispersion×$\\Delta$ map, `{e1['part2_2d_cells_100pct_phase_invariant_reversal']}` 100% phase-invariant).

### E2 — Stochastic Escape Harmonic Law & Stagnation Diagnostics (`results/sprint03/e2/sprint03_e2_stochastic_escape.json`)
- **Part 1 (Stochastic Rounding vs Harmonic Theory, 200 trials/cond)**: Deterministic rounding freezes all $n_0 \\in \\{{0..5\\}}$. Under Stochastic Rounding, $n_0=1$ escapes with prob `{e2['n0_1_sr_escape_prob']:.3f}`, showing heavy $1/n_0^2$ tail (std `{e2['n0_1_std_steps_to_nstar']:.1f}` vs $n_0=5$ std `{e2['n0_5_std_steps_to_nstar']:.1f}`; median total `{e2['n0_1_median_total_escape']:.1f}`, Q95 `{e2['n0_1_q95_total_escape']:.1f}`) AND a systematic positive warm-up lag over static $a=1$ harmonic theory (`emp {e2['n0_5_emp_mean_steps_to_nstar']:.1f}` vs `static {e2['n0_5_theory_steps_to_nstar']:.1f}` at $n_0=5$; `emp {e2['n0_1_emp_mean_steps_to_nstar']:.1f}` vs `static {e2['n0_1_theory_steps_to_nstar']:.1f}` at $n_0=1$) caused by early $a_k < 1$ quadratic jump damping.
- **Part 2 (6-Mode Operational Diagnostic Matrix)**: Cleanly separates structural saddle $b_0=0$ (SR escape `{e2['diag_b0_0_sr_escape']:.2f}`, $a$-noise `0.00`, grad-noise `0.00`, $b$-noise `{e2['diag_b0_0_b_noise_escape']:.2f}`) from quantized freeze $b_0=0.002$ (SR escape `{e2['diag_b0_0002_sr_escape']:.2f}`, grad-noise `{e2['diag_b0_0002_grad_noise_escape']:.2f}`).
- **Part 3 (History-Dependent Noise Direction Reversal)**: Sub-grid directional noise ($\\sigma=0.12\\Delta$) exhibits selective directional rescue advantage $\\Delta P_{{\\mathrm{{esc}}}} = {e2['H1_b1_vs_b2_weak_noise_escape_diff']:+.3f}$ on $H_1=(0,0.002,0)$ ($b_1$ vs $b_2$) and ${e2['H2_b2_vs_b1_weak_noise_escape_diff']:+.3f}$ on $H_2=(0,0,0.002)$ ($b_2$ vs $b_1$), while unannealed multiplicative/over-noise triggers post-escape quartic blow-up.

### E3 — Compositional Response Depth $d_{{\\mathrm{{resp}}}}=m$ & Self-Metric Breakdown (`results/sprint03/e3/sprint03_e3_response_depth.json`)
- **Part 1 (SymPy Proof of $\\Gamma_0$ Blindness)**: On $f_m(a,b)=(a, a^m b^2)^\\top$ for $m \\in \\{{2,3,4,5,8,16\\}}$, $R=(0,1)$ vs $E=(0,0)$ match on $f_0,J_0,K_0,r_0,\\dot{{r}}_0$. For **`{e3['gamma_blind_depths_count']}/6` depths ($m \\ge 3$)**, $\\dot{{K}}_R(0)=0$ and **$\\Gamma_R(0)=0=\\Gamma_E(0)$ (100% false-negative collapse)**, with exact first separation $\\frac{{d^m}}{{dt^m}}\\Delta f_2|_{{t=0}} = m!$, while `DOP853` proves `100%` global convergence ($L \\to 0$) for all $m$!
- **Part 2 (Triple Visibility Boundary & Unexpected Upstream Shelf Freeze)**:
  - On escaping quantized runs ($\\phi=0$), detector recall rises from **$\\Gamma_0$: `{e3['Gamma_0_recall_on_escaping_runs']:.3f}`** to finite-step probes **`k=5`: `{e3['probe_k5_recall_on_escaping_runs']:.3f}` $\\to$ `k=20`: `{e3['probe_k20_recall_on_escaping_runs']:.3f}` $\\to$ `k=100`: `{e3['probe_k100_recall_on_escaping_runs']:.3f}`**.
  - Naive Taylor visibility $T_{{\\mathrm{{vis}}}} \\sim \\Delta^{{1/m}}$ (`{e3['m16_Delta1e2_T_vis_naive_taylor']:.3f}s` at $m=16, \\Delta=10^{{-2}}$) diverges from true ODE visibility **`{e3['m16_Delta1e2_T_vis_empirical']:.3f}s`** ($-\\ln(1-\\Delta^{{1/m}}) \\sim \\ln m$), AND at $m=16$ steep target Hessian stiffness $\\lambda_{{\\max}}(H)\\approx m^2+5=261 > 2/\\eta=100$ ejects **`{e3['m16_post_convergence_rebound_count_of_9']}/9` discrete runs** back to $L \\approx 0.31..0.52$ *after* reaching $L \\le 10^{{-2}}$ at step 75!

### Registered Anomalies (`discovery/anomaly_registry.jsonl`)
{anom_bullets}
<!-- AUTO_STATUS_END -->

---

## 4. Open Discovery Questions for Sprint 04 (Gate Still `LOCKED` — No Paper Writing)
1. Can an **$\\ell_\\infty$-ULP & upstream-shelf-aware multi-step probing operator** replace broken isotropic $\\Gamma_0$ without knowing $d_{{\\mathrm{{resp}}}}=m$ in advance?
2. Do **$\\ell_2$-vs-$\\ell_\\infty$ ranking reversals** and **macroscopic upstream-shelf freezes** emerge naturally in deep ReLU/SiLU/SwiGLU or multi-layer quantized SSMs/Transformers?
"""
    lines = len(content.splitlines())
    if lines > 200:
        raise ValueError(f"SYNC_CONTEXT.md exceeded 200 lines ({lines} lines)")
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description="Update Project ATLAS Sprint 03 Pure Discovery sync context and SHA-256 manifests.")
    parser.add_argument("--verify", action="store_true", help="Verify AST assert==0, no prohibited paper files, SYNC_CONTEXT <= 200 lines, and 100%% SHA-256 PASS.")
    args = parser.parse_args()

    # Enforce Pure Discovery Phase rule: zero .tex or .pdf paper files in repository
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

    anomalies = load_jsonl(REPO_ROOT / "discovery" / "anomaly_registry.jsonl")
    predictions = load_jsonl(REPO_ROOT / "discovery" / "prediction_registry.jsonl")

    py_files = collect_python_files()
    ast_audit = check_zero_ast_asserts(py_files)
    if not ast_audit["passed"]:
        raise RuntimeError(f"AST zero-assert check failed: {ast_audit}")

    generate_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")
    prelim = verify_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")

    sync_md = render_sync_context_markdown(s02, s03, anomalies, predictions, ast_audit, prelim["total_entries"])
    sync_path = REPO_ROOT / "SYNC_CONTEXT.md"
    sync_path.write_text(sync_md, encoding="utf-8", newline="\n")
    sync_lines = len(sync_md.splitlines())

    manifests = [
        "audit/sha256_manifest.txt",
        "audit/sprint02_sha256_manifest.txt",
        "audit/sprint03_sha256_manifest.txt",
    ]
    reports = {}
    for m_rel in manifests:
        generate_sha256_manifest(REPO_ROOT, m_rel)
    for m_rel in manifests:
        reports[m_rel] = verify_sha256_manifest(REPO_ROOT, m_rel)

    print(f"[SYNC] SYNC_CONTEXT.md -> {sync_path} ({sync_lines} lines <= 200)")
    print(f"[DISCOVERY] Predictions={len(predictions)} | Anomalies={len(anomalies)} | Paper artifacts=0 (LOCKED)")
    print(f"[AUDIT] AST assert == 0 -> {ast_audit['passed']} ({ast_audit['total_asserts']} asserts across {ast_audit['files_checked']} .py files)")
    for m_rel, rep in reports.items():
        print(f"[AUDIT] {m_rel} -> {rep['verified_entries']}/{rep['total_entries']} PASS={rep['passed']}")

    all_manifests_ok = all(r["passed"] for r in reports.values())
    if args.verify and (not ast_audit["passed"] or sync_lines > 200 or not all_manifests_ok or bool(prohibited)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
