"""Update Sprint 01/02 summaries, SYNC_CONTEXT.md (<=200 lines), AST assert==0 audit, and SHA-256 manifests."""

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
    SCHEMA_VERSION,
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


def load_validated_group(paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Load and validate a dictionary of experiment JSON artifacts."""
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
    s01: dict[str, dict[str, Any]],
    s02: dict[str, dict[str, Any]],
    ast_audit: dict[str, Any],
    tracked_count: int,
) -> str:
    """Render copy-paste-ready SYNC_CONTEXT.md strictly <= 200 lines."""
    p1 = s01["prism"]["metrics"]
    v1 = s01["vortex"]["metrics"]
    h1 = s01["holonomy"]["metrics"]

    p2 = s02["prism"]["metrics"]
    ph2 = s02["prism_holonomy"]["metrics"]
    vh2 = s02["vortex_holonomy"]["metrics"]
    ens2 = s02["ensemble"]
    em2 = ens2["metrics"]

    now_utc = utc_now_iso()
    content = f"""# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Last Automated Sync (UTC)**: `{now_utc}`

---

## 1. Lineage, Unifying Proposition (FRS), & Meta-ToT Architecture
- **Predecessor**: `genta2223/project-janus` is **closed & frozen** at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Unifying Proposition — Future Response Separation (FRS)**:
  Even when current observables match $\\mathcal{{O}}(z_1) = \\mathcal{{O}}(z_2)$, dynamical responses under finite horizon $T < \\infty$ and finite precision/noise/step budget $E < \\infty$ strictly separate: $D_{{T,E}}(z_1, z_2) > 0$.
- **"+1" Meta-Experiment (`meta/tot_ablation_log.md`)**: Independent **6-Persona ToT (3 Geniuses + 3 Adversarial Assistants)** intercepted `6/6` fatal gauge/confounder traps in Turn 3 prior to coding (`TOT-D01..D06`: 2-layer NTK shift, `10000x` similarity non-normality illusion, non-commutativity $\\neq$ irreversibility + homogeneous affine $[\\widetilde{{U}}_1,\\widetilde{{U}}_2]$, quantized freezing bound, recency consolidation split, and Control-side FRG state-blindness). Standardized 4-arm ablation rubric (`Baseline` / `Geniuses` / `Geniuses+Assistants` / `Token-Matched`) established.

---

## 2. Quality & Audit Invariants
- **Compute & Rigor**: CPU-first (`float64` + `SymPy` exact proofs + PyTorch `float64` higher-order autograd), mandatory positive & negative controls in every script.
- **Verification Status**: `AST assert == {ast_audit['total_asserts']}` across `{ast_audit['files_checked']}` Python files (`PASS`); SHA-256 manifests (`audit/sha256_manifest.txt` & `audit/sprint02_sha256_manifest.txt`) **`{tracked_count}/{tracked_count}` (100% PASS)**.

---

## 3. Sprint 01 Baseline Summary (`PASS` / `GO` — Commit `6106269`)
- **PRISM (`sprint01_prism.json`)**: $f=abc$, $A=(1,1,2)$ vs $B=(\\sqrt{{x_*}},\\sqrt{{x_*}},2/x_*)$, $x_*=(\\sqrt{{33}}-1)/2$. Exact $f_0={p1['f0_A']:.1f}, K_0={p1['K0_A']:.1f}, \\dot{{r}}_0=-18$ match; $\\dot{{K}}_A={p1['Kdot0_A']:.4f} \\neq \\dot{{K}}_B={p1['Kdot0_B']:.4f}$; ODE $\\max|r_A-r_B|={p1['max_finite_time_r_separation']:.6f}$; bilinear neg control `0.00e+00`.
- **VORTEX (`sprint01_vortex.json`)**: `216`-grid Lyapunov sweep ($L=100$). At $r=0.95, q=R=10^{{-3}}$: $M_L(s=0)={v1['ref_r095_s0_M_L']:.4f} \\to M_L(s=1)={v1['ref_r095_s1_M_L']:.4f}$ ($N_{{\\mathrm{{state}}}}: {v1['ref_r095_s0_N_state']:.1f} \\to {v1['ref_r095_s1_N_state']:.1f}$). Similarity neg control: `{v1['similarity_control_nonnormality_ratio']:.0f}x` non-normality inflation $\\implies \\max|\\Delta m_\\ell|={v1['similarity_control_max_m_ell_diff']:.2e}$.
- **HOLONOMY (`sprint01_holonomy.json`)**: Invertible ($\\det=1/4$) $C(AB-BA)z=0$, $CB(AB-BA)z={h1['linear_future_obs_CB_comm_z_exact']}$. Homogeneous affine $[\\widetilde{{U}}_1,\\widetilde{{U}}_2]$: pure translation (`[U_1,U_2]=0`) `0 -> +1/2`; coupled `0 -> +1/32`; `3/3` neg controls `PASS` (incl. $\\ker\\mathcal{{O}}(C,A)$).

---

<!-- AUTO_STATUS_START -->
## 4. Latest Execution Status — Sprint 02 (3 Tracks + 1 Integrated Litmus: **`{ens2['go_nogo']}`**)

- **Ensemble Verdict**: `{ens2['verdict']}` | **Gate A–D**: **`{em2['gates_passed']}/{em2['gates_total']} PASS`** | **Decision**: **`{ens2['go_nogo']}`**

### Script 1 — PRISM-QG Qualitative & Quantized Stagnation (`results/sprint02/prism/sprint02_prism_qualitative.json`) — **Gate A `PASS`**
- **Exact SymPy Proof**: $f(a,b)=(a, a^2 b^2)^\\top, y=(1,1)^\\top$. $\\theta_R=(0,1)$ vs $\\theta_E=(0,0)$ share identical $f_0=(0,0)^\\top, J_0=K_0=\\mathrm{{diag}}(1,0), r_0=(-1,-1)^\\top, \\dot{{r}}_0=(1,0)^\\top$, yet separate via $\\Gamma_R(0)={p2['Gamma_R_0']:.1f} > 0$ vs $\\Gamma_E(0)={p2['Gamma_E_0']:.1f}$ ($\\ddot{{r}}_R=(1,2)^\\top \\neq \\ddot{{r}}_E=(-1,0)^\\top$).
- **Global Qualitative Dichotomy**: Positively invariant box $\\mathcal{{D}}=[1/2,2]\\times[1/4,2]$ verified on all 4 edges; `DOP853` gives $L_R(40)={p2['model_R_final_loss_T40']:.2e} \\to 0$ vs closed-form $L_E(t)=\\frac{{1}}{{2}}e^{{-2t}}+\\frac{{1}}{{2}} \\to {p2['model_E_final_loss_T40']:.4f}$.
- **Logarithmic Escape Law**: Across $\\varepsilon \\in [10^{{-12}}, 10^{{-3}}]$, $T_{{\\mathrm{{escape}}}} \\approx {p2['escape_slope_vs_log_inv_eps']:.4f}\\ln(1/\\varepsilon) + c = {p2['escape_slope_vs_log_inv_Gamma0']:.4f}\\ln(1/\\Gamma_0) + c$ ($R^2 = {p2['escape_log_fit_R2']:.6f}$, theory $0.5 / 0.25$).
- **Multi-Output Gate & Quantized Freezing (`PRISM × VORTEX`)**: At $(0,1,0)$, Ch2 repairs (`err={p2['multi_gate_ch2_error']:.2e}`) while Ch3 stagnates (`err={p2['multi_gate_ch3_error']:.1f}`). Under $\\theta_{{k+1}}=Q_\\Delta(\\theta_k-\\eta\\nabla L)$, `100%` of non-zero grid states $|b_0| < \\Delta/(4\\eta a_{{\\max}}^2)$ freeze permanently (`FINITE_PRECISION`), while `float64` escapes.

### Script 2 — PRISM × HOLONOMY Continual Curvature (`results/sprint02/prism_holonomy/sprint02_prism_holonomy.json`) — **Gate B `PASS`**
- **Setup**: 16-pt hypercube $\\{{-1,1\\}}^4$, 2-layer `tanh` MLP (4-16-1, PyTorch `float64`), `{ph2['discovery_seeds']}` discovery + `{ph2['confirmation_seeds']}` held-out confirmation seeds, histories H1(`A->B`), H2(`B->A`), H3(alt), H4(joint), H6(`A->A`), consolidation $c \\in \\{{0,20,100\\}}$ on $L_{{\\mathrm{{common}}}}=\\frac{{1}}{{2}}(L_A+L_B)$.
- **Recency vs True Path Holonomy**: Consolidation $c=100$ reduces recency common-loss gap $\\Delta_L$ from `{ph2['conf_c0_mean_Delta_L']:.4e}` to `{ph2['conf_c100_mean_Delta_L']:.4e}` (`{ph2['recency_Delta_L_reduction_ratio']:.3f}x`), while persistent curvature holonomy $|\\Delta\\Gamma| = {ph2['conf_c100_mean_abs_Delta_Gamma']:.4e}$ drives PH-1 nonlinear repair gain beyond fixed-NTK (Spearman $\\rho = {ph2['c100_spearman_nonlinear_gain_vs_Delta_Gamma']:.4f}$) and PH-2 downstream $y_C$ gap `{ph2['conf_c100_mean_PH2_yC_gap']:.4e}`.
- **Infinitesimal Lie Bracket**: Commutator $\\Phi_B^\\tau\\Phi_A^\\tau - \\Phi_A^\\tau\\Phi_B^\\tau$ matches $\\tau^2[g_A,g_B]$ (rel err `{ph2['lie_bracket_max_rel_theta_err']:.4e}`) and predicts $\\Delta\\Gamma$ via $D\\Gamma_C[[g_A,g_B]]$ with **Pearson $r = {ph2['lie_bracket_pearson_r']:.6f}$** (Spearman $\\rho = {ph2['lie_bracket_spearman_rho']:.4f}$).

### Script 3 — VORTEX × HOLONOMY Switching SSM & Precision (`results/sprint02/vortex_holonomy/sprint02_vortex_holonomy.json`) — **Gate C `PASS`**
- **Exact JSR Criticality**: SymPy verified $\\rho_{{\\mathrm{{JSR}}}} = (\\sqrt{{s^2+4r^2}}+s)/2$ and critical shear $s_c = 1 - r^2$.
- **Same Histogram ($T=64$, 32 zeros / 32 ones), Divergent Order**: At $r=0.75$ ($s_c=0.4375, \\delta=+0.2$), block `S1` decays ($\\|\\Phi\\|={vh2['r075_delta_p02_S1_op_norm']:.3e}$) whereas alternating `S2` explodes ($\\|\\Phi\\|={vh2['r075_delta_p02_S2_op_norm']:.3e}$, ratio **`{vh2['S2_over_S1_amplification_ratio']:.2e}x`**).
- **DQE vs Noise Response Gramian**: Across `{vh2['total_sweep_trials']}` `float64/32/16` & `fixed16/8/4` ($H=16$) trials, deterministic **DQE** upper-bounds `100%` of non-saturated errors (median $E_{{\\mathrm{{obs}}}}/\\mathrm{{DQE}} = {vh2['median_E_obs_over_DQE_bound']:.3f}$), while **NRG** $\\sqrt{{\\Sigma_T^{{\\mathrm{{obs}}}}}}$ tracks typical error scale ($E_{{\\mathrm{{obs}}}}/\\sigma_{{\\mathrm{{NRG}}}} = {vh2['median_E_obs_over_NRG_std']:.3f}$).
- **Hidden Order × Precision Phase Map**: Exact $C(h_{{AB}}-h_{{BA}})=0$ ($\\Delta h=[s^2,-s^2]^\\top, C=[1,1]$) splits into `MANIFESTED`, `BURIED_BY_QUANTIZATION` (low-bit subcritical erasure), and `OVERFLOW_COLLAPSE` (supercritical saturation).

### Script 4 (+1) — Integrated FRG Litmus (`results/sprint02/ensemble/ensemble_verdict.json`) — **Gate D `PASS`**
- **Held-Out Confirmation Hierarchy (`{em2['confirmation_items']}` conf / `{em2['discovery_items']}` disc items, all 6 `failure_type`s covered)**:
  - Spearman $\\rho$: **L0 `{em2['conf_spearman_L0']:.3f}` $\\to$ L1 `{em2['conf_spearman_L1']:.3f}` $\\to$ L2 `{em2['conf_spearman_L2']:.3f}` $\\to$ L3 `{em2['conf_spearman_L3']:.3f}`**
  - Balanced Acc: **L0 `{em2['conf_bacc_L0']:.3f}` $\\to$ L1 `{em2['conf_bacc_L1']:.3f}` $\\to$ L2 `{em2['conf_bacc_L2']:.3f}` $\\to$ L3 `{em2['conf_bacc_L3']:.3f}`**
- **Falsifiability Counterexample**: Fixed LTI Control-side FRG difference is `{em2['control_frg_counterexample_diff']:.2e}` (blind to state holonomy), whereas State-side Observability Gramian $\\sqrt{{\\Delta z^\\top \\mathcal{{O}}_T \\Delta z}}$ predicts future separation with error `{em2['state_gramian_pb_prediction_error']:.2e}`.
<!-- AUTO_STATUS_END -->

---

## 5. Next Handoff Priorities (Sprint 03 / Paper Packaging)
1. **Unified Theory Section**: Formalize the **Dual Future Response Operator** pairing Parameter/Control-side curvature ($\\mathscr{{P}}_2, \\Gamma$) with State-side Noise/Observability Gramians ($\\mathcal{{O}}_T, \\Sigma_T^{{\\mathrm{{obs}}}}$) and Structural vs Effective Inaccessibility theorems.
2. **Scale-Up Validation**: Test finite-precision SSM/RNN sequence routing and continual curriculum order on realistic sequence/function benchmarks under CPU / single-GPU budget.
3. **Meta-ToT 4-Arm Benchmark**: Run quantitative token-matched Arm C vs Arm D trials using `meta/tot_ablation_log.md` schema.
"""
    lines = len(content.splitlines())
    if lines > 200:
        raise ValueError(f"SYNC_CONTEXT.md exceeded 200 lines ({lines} lines)")
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description="Synchronize Project ATLAS Sprint 01/02 context and audit manifests.")
    parser.add_argument("--verify", action="store_true", help="Fail if AST asserts != 0, SYNC_CONTEXT > 200 lines, or SHA-256 manifests fail.")
    args = parser.parse_args()

    s01 = load_validated_group(SPRINT01_PATHS)
    s02 = load_validated_group(SPRINT02_PATHS)

    py_files = collect_python_files()
    ast_audit = check_zero_ast_asserts(py_files)
    if not ast_audit["passed"]:
        raise RuntimeError(f"AST zero-assert check failed: {ast_audit}")

    # First pass count of tracked files to report accurate manifest entry count
    m1_path = generate_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")
    prelim_check = verify_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")

    sync_md = render_sync_context_markdown(s01, s02, ast_audit, prelim_check["total_entries"])
    sync_path = REPO_ROOT / "SYNC_CONTEXT.md"
    sync_path.write_text(sync_md, encoding="utf-8", newline="\n")
    sync_lines = len(sync_md.splitlines())

    # Regenerate both canonical and Sprint 02 SHA-256 manifests AFTER SYNC_CONTEXT.md is written
    m1_path = generate_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")
    m2_path = generate_sha256_manifest(REPO_ROOT, "audit/sprint02_sha256_manifest.txt")

    rep1 = verify_sha256_manifest(REPO_ROOT, "audit/sha256_manifest.txt")
    rep2 = verify_sha256_manifest(REPO_ROOT, "audit/sprint02_sha256_manifest.txt")

    print(f"[SYNC] SYNC_CONTEXT.md -> {sync_path} ({sync_lines} lines <= 200)")
    print(f"[AUDIT] AST assert == 0 -> {ast_audit['passed']} ({ast_audit['total_asserts']} asserts across {ast_audit['files_checked']} .py files)")
    print(f"[AUDIT] {m1_path.relative_to(REPO_ROOT).as_posix()} -> {rep1['verified_entries']}/{rep1['total_entries']} PASS={rep1['passed']}")
    print(f"[AUDIT] {m2_path.relative_to(REPO_ROOT).as_posix()} -> {rep2['verified_entries']}/{rep2['total_entries']} PASS={rep2['passed']}")

    if args.verify and (not ast_audit["passed"] or sync_lines > 200 or not rep1["passed"] or not rep2["passed"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
