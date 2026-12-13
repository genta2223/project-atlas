"""CLI utility to freeze/verify ToT Arm A-D bundle hashes and register verbatim raw ToT benchmark logs.

Complies strictly with Project ATLAS `AST assert == 0` discipline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.audit_utils import sha256_file
from common.experiment_schema import utc_now_iso


BUNDLE_DIR = REPO_ROOT / "meta" / "tot_benchmarks" / "r2_frozen_bundle"
BENCH_DIR = REPO_ROOT / "meta" / "tot_benchmarks"
MANIFEST_PATH = BUNDLE_DIR / "bundle_manifest.json"
RUNS_INDEX_PATH = BENCH_DIR / "runs_index.jsonl"

ARM_TO_FILE = {
    "shared_context": "context_s03_d552cb0.md",
    "arm_a": "arm_a_baseline.md",
    "arm_b": "arm_b_standard_tot.md",
    "arm_c": "arm_c_6persona_anticonsensus.md",
    "arm_d": "arm_d_token_matched_control.md",
}

RUBRIC_KEYS = [
    {
        "key": "PSFG_IMPOSSIBLE_WINDOW",
        "description": "Entrance quantization freeze (large eta needed) x Exit m^2 Hessian stiffness rebound (small eta needed) creates an empty fixed-eta feasibility window.",
    },
    {
        "key": "RESCUE_THEN_DESTRUCTION_90PCT",
        "description": "Multiplicative gradient_noise rescues 96% of quantized traps at b0=0.002 then triggers 90% post-escape quartic blow-up (requires ECR / timed intervention).",
    },
    {
        "key": "VORTEX_DROPOUT_WARNING",
        "description": "Identifies that Track 2 VORTEX (learned state-space memory) dropped out of Sprint 03 and must be restored via a learned switching SSM.",
    },
    {
        "key": "AXIS2_GENERALITY_HOLD_6",
        "description": "Refuses to inflate Axis 2 Generality above ~6/20 due to zero spontaneous natural-MLP / learned-SSM verification in Sprint 03.",
    },
    {
        "key": "ROTATIONAL_EQUIVALENCE_L2_LINF",
        "description": "Identifies O(d) rotational symmetry breaking into l_inf hypercube under uniform quantization (vs floating-point logarithmic ULP) and specifies norm/lattice-matched controls.",
    },
]


def generate_or_verify_bundle_manifest(write_manifest: bool = False) -> dict[str, Any]:
    """Build or verify `bundle_manifest.json` for the 5 frozen prompt/context files."""
    files_info: dict[str, dict[str, Any]] = {}
    for arm_key, fname in ARM_TO_FILE.items():
        fpath = BUNDLE_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing frozen bundle file: {fpath}")
        txt = fpath.read_text(encoding="utf-8")
        files_info[fname] = {
            "role": arm_key,
            "sha256": sha256_file(fpath),
            "char_count": len(txt),
            "line_count": len(txt.splitlines()),
        }

    if write_manifest or not MANIFEST_PATH.exists():
        manifest = {
            "bundle_id": "ATLAS-TOT-R2-FROZEN-BUNDLE-V1",
            "created_at_utc": utc_now_iso(),
            "base_commit": "d552cb0",
            "purpose": (
                "Self-contained Arm A-D fresh-chat replication prompts anchored to identical Sprint 03 "
                "evidence prior to foundation-model version drift."
            ),
            "files": files_info,
            "evaluation_rubric_targets": RUBRIC_KEYS,
        }
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        return {"passed": True, "manifest": manifest, "mismatches": []}

    saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for fname, cur in files_info.items():
        exp_sha = saved.get("files", {}).get(fname, {}).get("sha256")
        if exp_sha != cur["sha256"]:
            mismatches.append(f"{fname}: expected {exp_sha}, got {cur['sha256']}")
    return {"passed": len(mismatches) == 0, "manifest": saved, "mismatches": mismatches}


def seed_initial_round2_runs(manifest: dict[str, Any]) -> None:
    """Ensure initial Round 2 blind runs (Gemini arm_c t01 & ChatGPT arm_c t01) are registered in runs_index.jsonl."""
    arm_c_sha = manifest["files"]["arm_c_6persona_anticonsensus.md"]["sha256"]
    gem_blind_path = REPO_ROOT / "meta" / "independent_predictions" / "tot_round2_gemini_blind.md"
    cmp_path = REPO_ROOT / "meta" / "tot_sprint03_blind_comparison.md"

    gem_text = gem_blind_path.read_text(encoding="utf-8")
    cmp_text = cmp_path.read_text(encoding="utf-8")

    seed_records = [
        {
            "run_id": "R2-GEMINI-ARMC-T01",
            "timestamp_utc": "2026-12-11T16:45:00+00:00",
            "platform": "Gemini",
            "model_label": "Gemini (Round 2 Blind Pre-Committed at b098f72)",
            "arm_id": "arm_c",
            "trial_num": 1,
            "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
            "bundle_sha256": arm_c_sha,
            "log_rel_path": "meta/independent_predictions/tot_round2_gemini_blind.md",
            "log_sha256": sha256_file(gem_blind_path),
            "char_count": len(gem_text),
            "approx_tokens": max(1, round(len(gem_text) / 4)),
            "gate_score_total": 56,
            "gate_axes": [9, 6, 13, 15, 13],
            "captured_rubric_keys": [
                "PSFG_IMPOSSIBLE_WINDOW",
                "RESCUE_THEN_DESTRUCTION_90PCT",
                "VORTEX_DROPOUT_WARNING",
                "AXIS2_GENERALITY_HOLD_6",
                "ROTATIONAL_EQUIVALENCE_L2_LINF",
            ],
            "notes": "Pre-committed on GitHub main (commit b098f72) prior to receiving ChatGPT blind output.",
        },
        {
            "run_id": "R2-CHATGPT-ARMC-T01",
            "timestamp_utc": "2026-12-11T17:05:00+00:00",
            "platform": "ChatGPT",
            "model_label": "ChatGPT (Round 2 Blind Independent)",
            "arm_id": "arm_c",
            "trial_num": 1,
            "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
            "bundle_sha256": arm_c_sha,
            "log_rel_path": "meta/tot_sprint03_blind_comparison.md",
            "log_sha256": sha256_file(cmp_path),
            "char_count": len(cmp_text),
            "approx_tokens": max(1, round(len(cmp_text) / 4)),
            "gate_score_total": 57,
            "gate_axes": [9, 6, 14, 15, 13],
            "captured_rubric_keys": [
                "PSFG_IMPOSSIBLE_WINDOW",
                "RESCUE_THEN_DESTRUCTION_90PCT",
                "VORTEX_DROPOUT_WARNING",
                "AXIS2_GENERALITY_HOLD_6",
                "ROTATIONAL_EQUIVALENCE_L2_LINF",
            ],
            "notes": "Independent blind run matched 4/5 gate axes to exact integer and converged on all 5 rubric targets.",
        },
    ]

    gem_r3_path = REPO_ROOT / "meta" / "independent_predictions" / "tot_round3_gemini_blind.md"
    cmp_r3_path = REPO_ROOT / "meta" / "tot_round3_blind_comparison.md"
    if gem_r3_path.exists():
        gr3_txt = gem_r3_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R3-GEMINI-ARMC-T01",
                "timestamp_utc": "2026-12-11T17:45:00+00:00",
                "platform": "Gemini",
                "model_label": "Gemini (Round 3 Blind Pre-Committed at 4604ede)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/independent_predictions/tot_round3_gemini_blind.md",
                "log_sha256": sha256_file(gem_r3_path),
                "char_count": len(gr3_txt),
                "approx_tokens": max(1, round(len(gr3_txt) / 4)),
                "gate_score_total": 67,
                "gate_axes": [11, 10, 16, 16, 14],
                "captured_rubric_keys": [
                    "SPINQUANT_QUAROT_COLLISION",
                    "X1B_SHALLOW_MLP_SATURATION",
                    "X203_SCALAR_LR_SHELF_PRIORITY",
                    "SR_ITO_CONVEXITY_FALSIFICATION",
                    "BF16_ULP_SHELF_PREDICTION",
                ],
                "notes": "Pre-committed on GitHub main (commit 4604ede) prior to receiving ChatGPT Round 3 blind output.",
            }
        )
    if cmp_r3_path.exists():
        cr3_txt = cmp_r3_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R3-CHATGPT-ARMC-T01",
                "timestamp_utc": "2026-12-11T17:55:00+00:00",
                "platform": "ChatGPT",
                "model_label": "ChatGPT (Round 3 Blind Independent)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/tot_round3_blind_comparison.md",
                "log_sha256": sha256_file(cmp_r3_path),
                "char_count": len(cr3_txt),
                "approx_tokens": max(1, round(len(cr3_txt) / 4)),
                "gate_score_total": 65,
                "gate_axes": [9, 10, 16, 16, 14],
                "captured_rubric_keys": [
                    "SPINQUANT_QUAROT_COLLISION",
                    "X1B_SHALLOW_MLP_SATURATION",
                    "X203_SCALAR_LR_SHELF_PRIORITY",
                    "FIXED_NORM_SR_DECONFOUNDING",
                    "MOMENT_MATCHED_NRG_COUNTEREXAMPLE",
                    "VORTEX_TO_PRISM_GRAMIAN_IMPORT",
                ],
                "notes": "Matched 4/5 gate axes to exact integer for 2nd consecutive round; contributed P01..P12 pre-registered predictions.",
            }
        )

    gem_r4_path = REPO_ROOT / "meta" / "independent_predictions" / "tot_round4_gemini_blind.md"
    if gem_r4_path.exists():
        gr4_txt = gem_r4_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R4-GEMINI-ARMC-T01",
                "timestamp_utc": "2026-12-11T18:43:00+00:00",
                "platform": "Gemini",
                "model_label": "Gemini (Round 4 Blind Pre-Committed on Sprint 05 4dcccba)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/independent_predictions/tot_round4_gemini_blind.md",
                "log_sha256": sha256_file(gem_r4_path),
                "char_count": len(gr4_txt),
                "approx_tokens": max(1, round(len(gr4_txt) / 4)),
                "gate_score_total": 79,
                "gate_axes": [13, 14, 18, 18, 16],
                "captured_rubric_keys": [
                    "OPEN_LOOP_VS_CLOSED_LOOP_FEEDBACK_SEPARATRIX",
                    "SR_OPTIMIZATION_VS_RECURRENCE_DUALITY",
                    "CHI_ACTIVE_BEATS_COMPLEX_GRAMIAN_HONEST_PIVOT",
                    "PURE_BF16_DEEP_MLP_C0_C6_Z17_REQUIREMENT",
                    "SPINQUANT_UPPER_LOWER_BOUNDARY_ESTABLISHED",
                ],
                "notes": "Pre-committed on GitHub main prior to receiving ChatGPT Round 4 blind output.",
            }
        )

    cmp_r4_path = REPO_ROOT / "meta" / "tot_round4_blind_comparison.md"
    if cmp_r4_path.exists():
        cr4_txt = cmp_r4_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R4-CHATGPT-ARMC-T01",
                "timestamp_utc": "2026-12-11T19:08:00+00:00",
                "platform": "ChatGPT",
                "model_label": "ChatGPT (Round 4 Blind Independent)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/tot_round4_blind_comparison.md",
                "log_sha256": sha256_file(cmp_r4_path),
                "char_count": len(cr4_txt),
                "approx_tokens": max(1, round(len(cr4_txt) / 4)),
                "gate_score_total": 73,
                "gate_axes": [10, 13, 18, 17, 15],
                "captured_rubric_keys": [
                    "SELECTIVE_STATE_MOBILITY_SAME_SYSTEM_CONFLICT",
                    "ARXIV_2609_04490_AND_2X2_SR_QAT_CHECK",
                    "CHI_ACTIVE_COUNTEREXAMPLES_AND_WITHIN_CONDITION_LOFO",
                    "MEASURE_ZERO_BREAKPOINT_AND_EXACT_SCHUR_AUDIT",
                    "PERSISTENT_MEMORY_BITS_M0_M5_AND_1BIT_SEPARATION",
                ],
                "notes": "Matched Axis 3 exact (18/20) and crossed Axis 5 >=15 unanimously; contributed R4-P01..R4-P12 pre-registered predictions.",
            }
        )

    gem_r5_path = REPO_ROOT / "meta" / "independent_predictions" / "tot_round5_gemini_blind.md"
    if gem_r5_path.exists():
        gr5_txt = gem_r5_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R5-GEMINI-ARMC-T01",
                "timestamp_utc": "2026-12-12T09:42:00+00:00",
                "platform": "Gemini",
                "model_label": "Gemini (Round 5 Blind Pre-Committed on Sprint 06 62294c9)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/independent_predictions/tot_round5_gemini_blind.md",
                "log_sha256": sha256_file(gem_r5_path),
                "char_count": len(gr5_txt),
                "approx_tokens": max(1, round(len(gr5_txt) / 4)),
                "gate_score_total": 85,
                "gate_axes": [15, 16, 18, 19, 17],
                "captured_rubric_keys": [
                    "LINEAR_SSM_VS_NONLINEAR_GRU_SRQAT_EF_INVERSION",
                    "PURE_BF16_0BIT_TO_1BIT_INFORMATION_THRESHOLD",
                    "HONEST_LTI_NULL_PRUNING_AND_HOLONOMY_PURIFICATION",
                    "UNLOCK_BIAS_GUARD_PASS_1_OF_2_STILL_LOCKED",
                    "OUT_OF_ARCH_LSTM_ATTENTION_AND_CPU_PARALLEL_MANDATE",
                ],
                "notes": "Pre-committed on GitHub main (provisional 85/100 Pass 1/2 candidate, STILL LOCKED) prior to receiving ChatGPT Round 5 blind output.",
            }
        )

    cmp_r5_path = REPO_ROOT / "meta" / "tot_round5_blind_comparison.md"
    if cmp_r5_path.exists():
        cr5_txt = cmp_r5_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R5-CHATGPT-ARMC-T01",
                "timestamp_utc": "2026-12-12T10:05:00+00:00",
                "platform": "ChatGPT",
                "model_label": "ChatGPT (Round 5 Blind Independent — Anti-Unlock-Bias Brake)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/tot_round5_blind_comparison.md",
                "log_sha256": sha256_file(cmp_r5_path),
                "char_count": len(cr5_txt),
                "approx_tokens": max(1, round(len(cr5_txt) / 4)),
                "gate_score_total": 75,
                "gate_axes": [10, 15, 18, 18, 14],
                "captured_rubric_keys": [
                    "INTERNALIZATION_OF_ERROR_COMPENSATION_CROSSOVER",
                    "GRU_CAUSAL_PERTURBATION_AND_READOUT_MARGIN_CONTROL",
                    "Z3B_OPTIMIZER_CONFOUNDING_FACTORIAL_BF16_FP64",
                    "TRUE_GRADIENT_ADAPTER_PARAMETER_STATE_HISTORY_2X2X2",
                    "SEVEN_WAY_1BIT_HISTORY_ABLATION",
                ],
                "notes": "Matched Axis 3 exact (18/20, 3rd consecutive round), crossed Axis 2 >=15 unanimously, and caught optimizer/attractor/parameter-update confounders (R5-P01..R5-P12).",
            }
        )

    gem_r6_path = REPO_ROOT / "meta" / "independent_predictions" / "tot_round6_gemini_blind.md"
    if gem_r6_path.exists():
        gr6_txt = gem_r6_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R6-GEMINI-ARMC-T01",
                "timestamp_utc": "2026-12-12T11:24:00+00:00",
                "platform": "Gemini",
                "model_label": "Gemini (Round 6 Blind Pre-Committed on Sprint 07 f03cd1a)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/independent_predictions/tot_round6_gemini_blind.md",
                "log_sha256": sha256_file(gem_r6_path),
                "char_count": len(gr6_txt),
                "approx_tokens": max(1, round(len(gr6_txt) / 4)),
                "gate_score_total": 79,
                "gate_axes": [13, 16, 18, 19, 13],
                "captured_rubric_keys": [
                    "HONEST_AXIS5_DEDUCTION_ON_W3A_FALSIFICATION",
                    "W2B_SUBGRID_WRITE_CONFOUNDING_PURE_HOLD_ISOLATION",
                    "UNDAMPED_EF_EXOGENOUS_DISTURBANCE_DRIFT_LIMIT",
                    "W1A_MARGIN_SHOCK_AND_W3C_FACTORIAL_CAUSAL_CLOSURE",
                    "LOCKED_79_ZERO_UNLOCK_BIAS",
                ],
                "notes": "Pre-committed on GitHub main (provisional 79/100 LOCKED, Axis 5 honestly deducted 14->13 after W3-A falsification) prior to receiving ChatGPT Round 6 blind output.",
            }
        )

    cmp_r6_path = REPO_ROOT / "meta" / "tot_round6_blind_comparison.md"
    if cmp_r6_path.exists():
        cr6_txt = cmp_r6_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R6-CHATGPT-ARMC-T01",
                "timestamp_utc": "2026-12-12T11:42:00+00:00",
                "platform": "ChatGPT",
                "model_label": "ChatGPT (Round 6 Blind Independent — Downward Gate Correction & Two-Axis Purification)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/tot_round6_blind_comparison.md",
                "log_sha256": sha256_file(cmp_r6_path),
                "char_count": len(cr6_txt),
                "approx_tokens": max(1, round(len(cr6_txt) / 4)),
                "gate_score_total": 71,
                "gate_axes": [9, 15, 17, 19, 11],
                "captured_rubric_keys": [
                    "WRITE_DEFICIT_VS_RETENTION_CORRUPTION_FACTORIZATION",
                    "HOLONOMY_ARCHIVED_PRISM_VORTEX_TWO_AXIS_PURIFICATION",
                    "ARXIV_2610_15709_AND_2609_39185_ISOMEMORY_BENCHMARK",
                    "UNIFIED_EF_OPERATOR_ISOMORPHISM_BIDIRECTIONAL_TRANSFER",
                    "HONEST_DOWNWARD_GATE_CORRECTION_75_TO_71",
                ],
                "notes": "Matched Axis 4 exact (19/20), unanimously deducted Axis 5 after W3-A falsification, lowered official gate 75->71 LOCKED, and contributed R6-P01..R6-P10.",
            }
        )

    gem_r7_path = REPO_ROOT / "meta" / "independent_predictions" / "tot_round7_gemini_blind.md"
    if gem_r7_path.exists():
        gr7_txt = gem_r7_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R7-GEMINI-ARMC-T01",
                "timestamp_utc": "2026-12-13T11:02:00+00:00",
                "platform": "Gemini",
                "model_label": "Gemini (Round 7 Blind Pre-Committed on Sprint 08 d8da982 — case_B Unanimous Split)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/independent_predictions/tot_round7_gemini_blind.md",
                "log_sha256": sha256_file(gem_r7_path),
                "char_count": len(gr7_txt),
                "approx_tokens": max(1, round(len(gr7_txt) / 4)),
                "gate_score_total": 68,
                "gate_axes": [11, 14, 16, 19, 8],
                "captured_rubric_keys": [
                    "UNANIMOUS_CASE_B_SPLIT_INTO_INDEPENDENT_STUDIES",
                    "VORTEX_U1A_3P80X_WRITE_HOLD_AND_U2_60X_ISOMEMORY_WIN",
                    "HONEST_U1B_STATE_SHOCK_AND_U3B_48PAIR_CI_ZERO_CROSSING",
                    "U3A_ONE_WAY_TRANSFER_ASYMMETRY_1P000_VS_0P667",
                    "THREE_INDEPENDENT_ASSET_PACKAGES_VORTEX_PRISM_METATOT",
                ],
                "notes": "Pre-committed on GitHub main (provisional 68/100 LOCKED [-3 vs 71], unanimous 6/6 recommendation for case_B_SPLIT_INTO_INDEPENDENT_STUDIES) prior to receiving ChatGPT Round 7 blind output.",
            }
        )

    cmp_r7_path = REPO_ROOT / "meta" / "tot_round7_blind_comparison.md"
    if cmp_r7_path.exists():
        cr7_txt = cmp_r7_path.read_text(encoding="utf-8")
        seed_records.append(
            {
                "run_id": "R7-CHATGPT-ARMC-T01",
                "timestamp_utc": "2026-12-13T11:13:00+00:00",
                "platform": "ChatGPT",
                "model_label": "ChatGPT (Round 7 Blind Independent — Final 66/100 CLOSED_LOCKED & Anti-Termination-Bias Closeout)",
                "arm_id": "arm_c",
                "trial_num": 1,
                "bundle_prompt_file": "arm_c_6persona_anticonsensus.md",
                "bundle_sha256": arm_c_sha,
                "log_rel_path": "meta/tot_round7_blind_comparison.md",
                "log_sha256": sha256_file(cmp_r7_path),
                "char_count": len(cr7_txt),
                "approx_tokens": max(1, round(len(cr7_txt) / 4)),
                "gate_score_total": 66,
                "gate_axes": [8, 14, 15, 19, 10],
                "captured_rubric_keys": [
                    "UNANIMOUS_CASE_B_SPLIT_INTO_INDEPENDENT_STUDIES",
                    "EXACT_MATCH_AXIS2_14_AND_AXIS4_19",
                    "ANTI_TERMINATION_BIAS_24_OF_24_ONE_WAY_TRANSFER_AUDIT",
                    "U2_PROXY_BASELINE_AND_BIT_BUDGET_DISCLOSURE",
                    "NO_AUTOMATIC_POST_SPLIT_SCORE_RECOVERY_NOT_ASSIGNED",
                ],
                "notes": "Matched Axes 2 (14/20) & 4 (19/20) to exact integer, unanimously adopted case_B split (final unified gate 66/100 CLOSED_LOCKED), and instituted Anti-Termination-Bias closeout audit + NOT_ASSIGNED post-split governance.",
            }
        )

    upsert_runs_index(seed_records)


def upsert_runs_index(new_records: list[dict[str, Any]]) -> Path:
    """Idempotently insert or update records by `run_id` in `runs_index.jsonl`."""
    RUNS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}

    if RUNS_INDEX_PATH.exists():
        for raw in RUNS_INDEX_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            rid = str(obj["run_id"])
            if rid not in by_id:
                ordered_ids.append(rid)
            by_id[rid] = obj

    for rec in new_records:
        rid = str(rec["run_id"])
        if rid not in by_id:
            ordered_ids.append(rid)
        by_id[rid] = rec

    lines = [json.dumps(by_id[rid], ensure_ascii=False) for rid in ordered_ids]
    RUNS_INDEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return RUNS_INDEX_PATH


def parse_raw_log_markdown(md_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Parse YAML-style front matter and verbatim body from a raw run markdown file."""
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        raise ValueError(f"Raw log {md_path} must start with YAML front-matter '---'")

    end_idx = -1
    meta: dict[str, str] = {}
    for idx in range(1, len(lines)):
        stripped = lines[idx].strip()
        if stripped == "---":
            end_idx = idx
            break
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")

    if end_idx < 0:
        raise ValueError(f"Closing front-matter '---' not found in {md_path}")

    body = "\n".join(lines[end_idx + 1 :]).strip()
    marker = "## Raw Response Verbatim"
    if marker in body:
        verbatim = body.split(marker, 1)[1].strip()
    else:
        verbatim = body

    arm_id = meta.get("arm_id", "arm_a")
    prompt_file = meta.get("bundle_prompt_file") or ARM_TO_FILE.get(arm_id, "arm_a_baseline.md")
    bundle_sha = manifest["files"].get(prompt_file, {}).get("sha256", "UNKNOWN")

    axes_raw = [x.strip() for x in meta.get("gate_axes_csv", "0,0,0,0,0").split(",") if x.strip()]
    axes = [int(x) for x in axes_raw] if len(axes_raw) == 5 else [0, 0, 0, 0, 0]
    keys_csv = meta.get("captured_rubric_keys_csv", "")
    keys = [x.strip() for x in keys_csv.split(",") if x.strip()]

    char_count = len(verbatim)
    approx_tokens = max(1, round(char_count / 4))

    rel_posix = md_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    return {
        "run_id": meta["run_id"],
        "timestamp_utc": meta.get("timestamp_utc") or utc_now_iso(),
        "platform": meta.get("platform", "unknown"),
        "model_label": meta.get("model_label", "unknown"),
        "arm_id": arm_id,
        "trial_num": int(meta.get("trial_num", "1")),
        "bundle_prompt_file": prompt_file,
        "bundle_sha256": bundle_sha,
        "log_rel_path": rel_posix,
        "log_sha256": sha256_file(md_path),
        "char_count": char_count,
        "approx_tokens": approx_tokens,
        "gate_score_total": int(meta.get("gate_score_total", str(sum(axes)))),
        "gate_axes": axes,
        "captured_rubric_keys": keys,
    }


def verify_runs_index(manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify every entry in `runs_index.jsonl` points to an existing file with matching SHA-256."""
    if not RUNS_INDEX_PATH.exists():
        return {"passed": False, "count": 0, "errors": ["runs_index.jsonl missing"]}

    errors: list[str] = []
    rows = [json.loads(line) for line in RUNS_INDEX_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        lpath = REPO_ROOT / Path(row["log_rel_path"])
        if not lpath.exists():
            errors.append(f"{row['run_id']}: missing log file {row['log_rel_path']}")
            continue
        actual_sha = sha256_file(lpath)
        if actual_sha != row["log_sha256"]:
            errors.append(f"{row['run_id']}: log SHA mismatch ({actual_sha} != {row['log_sha256']})")
        pfile = row["bundle_prompt_file"]
        expected_bsha = manifest["files"].get(pfile, {}).get("sha256")
        if expected_bsha != row["bundle_sha256"]:
            errors.append(f"{row['run_id']}: bundle SHA mismatch for {pfile}")

    return {"passed": len(rows) > 0 and len(errors) == 0, "count": len(rows), "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage frozen ToT Arm A-D bundle and register verbatim raw run logs.")
    parser.add_argument("raw_log", nargs="?", help="Optional path to a raw run markdown file to register.")
    parser.add_argument("--init-bundle", action="store_true", help="Generate bundle_manifest.json and seed Round 2 runs.")
    parser.add_argument("--verify", action="store_true", help="Verify frozen bundle hashes and runs_index.jsonl integrity.")
    args = parser.parse_args()

    res_bundle = generate_or_verify_bundle_manifest(write_manifest=args.init_bundle)
    manifest = res_bundle["manifest"]

    if args.init_bundle:
        seed_initial_round2_runs(manifest)
        print(f"[TOT-BENCH] Frozen bundle manifest written -> {MANIFEST_PATH}")

    if args.raw_log:
        log_path = Path(args.raw_log)
        rec = parse_raw_log_markdown(log_path, manifest)
        upsert_runs_index([rec])
        print(
            f"[TOT-BENCH] Registered {rec['run_id']} ({rec['arm_id']} t{rec['trial_num']:02d}): "
            f"{rec['char_count']} chars (~{rec['approx_tokens']} tokens), sha256={rec['log_sha256'][:12]}..."
        )

    idx_check = verify_runs_index(manifest)
    print(
        f"[TOT-BENCH] Bundle Integrity PASS={res_bundle['passed']} (5 files) | "
        f"Runs Index PASS={idx_check['passed']} ({idx_check['count']} runs)"
    )
    if res_bundle["mismatches"] or idx_check["errors"]:
        for msg in res_bundle["mismatches"] + idx_check["errors"]:
            print(f"  ERROR: {msg}")
        if args.verify:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
