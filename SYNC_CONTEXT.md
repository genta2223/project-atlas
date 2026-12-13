# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`) + Mirrored to `G:\マイドライブ\project-atlas`
> **Unified Program Status (`meta/final_unified_verdict.md`)**: **`CLOSED_LOCKED` at `66/100`** (`49 -> 56 -> 65 -> 73 -> 75 -> 71 -> 66 CLOSED_LOCKED`; Paper/Preprint Mode **STRICTLY FROZEN**, `0` `.tex`/`.pdf` files, **no unified Sprint 09**).
> **Binding ToT Round 7 Decision (`12/12` Unanimous)**: **`case_B_SPLIT_INTO_INDEPENDENT_STUDIES`** — Non-destructively migrated (`meta/asset_migration_map.json`: `157` files = `PRISM:42`, `VORTEX:30`, `SHARED:20`, `HOLONOMY_ARCHIVE:21`, `META:44`). Post-split `PRISM_INDEPENDENT` & `VORTEX_INDEPENDENT` start at **`initial_score: NOT_ASSIGNED`**.
> **Last Automated Sync (UTC)**: `2026-12-13T11:23:38+00:00`

---

## 1. Final Closeout Verdict, ToT Round 7 Reconciliation, & Audit Governance
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **ToT Round 7 Final Reconciliation (`meta/tot_round7_blind_comparison.md`)**: Gemini pre-committed (`d0df0d2`: **`68/100`** `[11,14,16,19,8]`) vs ChatGPT blind (**`66/100`** `[8,14,15,19,10]`) — **Axes 2 (`14/20`) & 4 (`19/20`) exact integer match**, unanimous **`case_B_SPLIT_INTO_INDEPENDENT_STUDIES`**, final unified gate **`66/100 CLOSED_LOCKED`**.
- **Master Claim Ledger (`meta/final_unified_verdict.md`)**: **`10` Verified & Migrated** (`VC-01..10`) | **`5` Inconclusive** (`IC-01..05`) | **`10` Withdrawn** (`WC-01..10` in `meta/withdrawn_claims.md`).
- **Closeout Scoped Audits (`scripts/audit_closeout_transfer_and_assets.py`)**:
  - **Action 1 (`results/closeout/transfer_and_baseline_audit.json` — Anti-Termination-Bias Guard)**: Verified **zero target/future-residual leakage** in `U3-A` `VORTEX -> PRISM` **`24/24` (`1.0000`)** one-way transfer (`Clopper-Pearson 95% lower = 0.8575`, exact two-sided McNemar vs `Naive 16/24` **`p = 0.007812`**, vs `Probe3 19/24` `p = 0.0625`, preserved under `SHARED`); documented `U2` `LDD` (`arXiv:2609.39185`) & `BDR` (`arXiv:2610.15709`) as **in-house `INSPIRED_BY_PROXY` implementations** (`0` residual bits vs `External_EF` `float64` residual).
  - **Action 2 (`results/closeout/prism_independent_check.json`)**: Zero-reuse independent SymPy + `float64` check re-verified $f(a,b)=(a,a^2b^2)$ initial $(f_0,J_0,K_0,\nabla L_0)$ equivalence (`(0,1)` vs `(0,0)`) with $\ddot{f}_2(0)=2\neq 0$ separation, and exact Schur bound $\eta_b < (2-257\eta_a)/(4-2\eta_a)$ with static `C3` ceiling **`0.033206 < 0.0625`** (`PASS=True`).
- **Audit Status**: **`AST assert == 0`** across `33` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..08`) **`157/157` (100% PASS)**, `59` pre-registered predictions, `29` anomalies, `12` ToT runs (`runs_index.jsonl`), `12` prior-art clusters, `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–07 Condensed Foundation (`6106269` $\to$ `f03cd1a`, 100% Preserved)
- **Sprints 01–06**: Exact $(f_0,K_0)$ split; `7400` measure-zero PSFG breakpoints + Schur `0.033206 < 0.0625`; fixed-$R=0.032$ radial drift; equal-cov Noise A vs B; SpinQuant Upper-Clip vs Lower-Freeze; SSM (`RN-QAT×EF` `0.485`) vs GRU (`SR-QAT×EF` `0.637`).
- **Sprint 07 (`W1`–`W3`)**: Equal-output-margin shock (`SR_QAT_GRU 0.7856` vs `RN_QAT_GRU 0.2872`, SSM SR slope `0.6800`); toy Binary (`+0.4817`) vs Continuous (`-0.0121`) sign flip & $d=16$ `Quantized_LSTM` (`0.6952`); 7-way `1`-bit ablation (`0.7675`, `+0.4100`); paired $5\times 2$ `BF16/FP64` (`momentum` $I_M=+0.1250$); `W3-A` `|I_PVH|=0.0014` falsification (`HOLONOMY` archived).

---

<!-- AUTO_STATUS_START -->
## 3. Final Unified Sprint Execution Record — Sprint 08 (`U1` / `U2` / `U3` & `R6-P01..P10` Scorecard)

### U1 — Write-Deficit vs. Retention-Corruption Temporal EF Factorization & 3-Control GRU Shock (`results/sprint08/u1/sprint08_u1_write_hold_factorization.json`)
- **U1-A (`4×5` Error Condition $\times$ EF Window on Confirmation $d=16$ `SSM / GRU / Quantized_LSTM` — `R6-P01`)**:
  - Under **Write-Deficit (`W1N0`)**: Write-Only EF (`E10 - E00`) achieves **`+0.2324`** vs Hold-Only EF (`E01 - E00`) **`+0.0612`** (`3.80x` ratio; `W1N1` `E11_reset - E00 = +0.1497`, `carry - reset = +0.0025`).
  - Under **Pure Hold Disturbance (`W0N1`)**: `0`-bit `SR-QAT` gated hold (`GRU/LSTM` `E00`) beats `RN-QAT` on Binary by **`+0.1405`**, while Hold-Only EF (`E01 - E00`) shifts from **`+0.1637`** (Binary) to **`+0.0607`** (Continuous; diff **`-0.1030`**); exact $\Delta J$ identity error `2.22e-16`.
- **U1-B (3-Control `SR_QAT_GRU` vs `RN_QAT_GRU` Shock Restoration — `R6-P02` FALSIFIED)**: Recovery advantage `SR - RN`: Output-matched **`+0.8575`**, State-L2-matched **`+0.0000`**, Relative-matched **`+0.0425`** (min gap `+0.0000`, max wrong-attractor flip ratio **`1260.000x`**).

### U2 — 2D Iso-Memory Compensation Phase Diagram vs. 2026 Proxy Baselines (`results/sprint08/u2/sprint08_u2_isomemory_compensation.json`)
- **Exact Bounds & Tangent Noise Limit (`R6-P03..P05`)**: `float64` iso-memory drift `4.04e-14`; undisturbed `External_EF` bound $|p_\phi^\top d_t| \le \frac{\Delta}{2}\|p_\phi\|_1$ has **`0` violations** (`max ratio = 0.9999`); tangent noise $\mathrm{MSE}_{\mathrm{EF}}/(T\sigma_w^2) = 1.0080$.
- **Normal-Contraction $\times$ Tangent-EF Complementarity & Proxy Baselines (`R6-P06, P07`)**: Under oblique normal noise, `$(\lambda=0.5 + \mathrm{EF})$` cuts total 2D MSE by **`60.01x`** vs `$(\lambda=1.0 + \mathrm{EF})$` and cuts tangent MSE by **`20.76x`** vs `0`-bit `RN/SR`. On undisturbed oblique $T=128$ hold, `External_EF` (`float64` residual) beats `0`-residual-bit proxy `Low_Discrepancy_Dither` (`arXiv:2609.39185` type) by **`18.88x`** and proxy `Bounded_Directional_Rounding` (`arXiv:2610.15709` type) by **`2.18x`**.

### U3 — Unified EF Operator Isomorphism, 48-Pair BF16 Bootstrap CI, & HOLONOMY Closeout (`results/sprint08/u3/sprint08_u3_bidirectional_mechanism.json`)
- **U3-A (Exact $s_{k+1} = J_k s_k + (I - J_k) r_k$ & One-Way Transfer — `R6-P09`)**: Exact operator residual **`7.25e-16`**; zero-shot `Operator_Isomorphism` sign accuracy **`VORTEX -> PRISM = 1.0000`** (`24/24`, `Naive=0.6667`, `Probe3=0.7917`) & **`PRISM -> VORTEX = 0.6667`** (`16/24`, `Naive=0.5833`, `Probe3=0.4167`).
- **U3-B (Pooled `48`-Pair [`+32` Fresh] $L=8$ `BF16 vs FP64` Bootstrap CI — `R6-P08`)**: `fixed_GD` $\Delta P_{\mathrm{prec}} = -0.1042$; `momentum` **$I_M = +0.0417$ (`95% CI [-0.1250, +0.2083]`)**; `sign_memory` **$I_M = +0.0417$ (`95% CI [-0.1042, +0.1875]`)**.
- **U3-C (HOLONOMY TOST Closeout — `R6-P10`)**: $\|\phi_{UV}(0)-\phi_{VU}(0)\|_2 = 0.0021 \to 0.0021$ at step 16; $\Delta J(16) = +0.00000$, `90% CI [-0.00090, +0.00090]` inside $(-0.02, +0.02)$ (**`TOST p = 0.00e+00`, equivalent=`True`**).

### Sprint 08 R6 Scorecard (`results/sprint08/prediction_scorecard_r6.json` — `10` Scored) & Final Disposition
- **Scorecard**: `CONFIRMED`: `4` | `PARTIALLY_CONFIRMED`: `5` | `FALSIFIED`: `1` | **Final Outcome**: **`case_B_SPLIT_INTO_INDEPENDENT_STUDIES` (`66/100 CLOSED_LOCKED`)**.
- **Prior Anomalies (`26`)**: `S03` (`6`), `S04` (`7`), `S05` (`6`), `S06` (`4`), `S07` (`3`); **Sprint 08 (`3`)**:
- **`ANOM-S08-U2-01` (`REPRODUCED_ANOMALY`)**: Oblique Iso-Memory Complementarity (Normal Contraction x Tangent EF) & Boundary Separation Against Bounded Directional Rounding / Low-Discrepancy Dither
- **`ANOM-S08-U1-01` (`REPRODUCED_ANOMALY`)**: Temporal EF Factorization De-Confounds Sub-Grid Write-Deficit From Pure Hold Retention-Corruption Across d=16 SSM/GRU/LSTM
- **`ANOM-S08-U3-01` (`REPRODUCED_ANOMALY`)**: Unified EF Operator Isomorphism Bidirectional Transfer, 48-Pair BF16 Rescue Bootstrap CI, & HOLONOMY TOST Closeout
<!-- AUTO_STATUS_END -->

---

## 4. Post-Closeout Independent Study Governance (`initial_score: NOT_ASSIGNED`)
1. **Unified Project ATLAS is officially closed (`66/100 CLOSED_LOCKED`)**: Do **not** launch a unified Sprint 09 or author unified manuscripts.
2. **Independent Studies (`Study A: PRISM_INDEPENDENT`, `Study B: VORTEX_INDEPENDENT`)**: Start at `initial_score: NOT_ASSIGNED` (`paper_packaging_frozen: true`), importing verified building blocks from `meta/asset_migration_map.json` only after standalone proposition lock and independent gate evaluation.
