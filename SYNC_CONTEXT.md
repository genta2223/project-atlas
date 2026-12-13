# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`) + Mirrored to `G:\マイドライブ\project-atlas`
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 71/100 LOCKED` [`-4` pts honest Round 6 correction, range `71–79`]; unlock requires $\ge 85/100$, $\ge 15/20$ all active axes, 0 fatal disqualifiers, 2 consecutive passes).
> **Active Scope (`meta/track_scope_revision.md`)**: **`PRISM (ACTIVE) × VORTEX (ACTIVE_PRIMARY)` Two-Axis Core** | **`HOLONOMY (ARCHIVED_FROZEN)`** (`10` withdrawn claims & `10` preserved assets in `meta/withdrawn_claims.md`).
> **Last Automated Sync (UTC)**: `2026-12-13T11:07:13+00:00`

---

## 1. Two-Axis Unifying Core (`PRISM × VORTEX`) & ToT Round 6–7 Blind Governance
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Two-Axis Core**: Finite-precision systems separate **Write-Deficit** (sub-grid intentional update erasure, rescued by residual `Error Feedback` / persistent optimizer moments via $s_{k+1} = J_k s_k + (I - J_k) r_k$) from **Retention-Corruption** (hold-phase disturbance drift, where `0`-bit nonlinear / normal contraction $|\lambda|<1$ rejects off-manifold noise while tangent EF bounds internal oblique rounding to $|p^\top d_t| \le \frac{\Delta}{2}\|p\|_1$).
- **ToT Round 6 Official Gate (`meta/tot_round6_blind_comparison.md`)**: Gemini pre-committed (`edf25bc`: **`79/100`** `[13,16,18,19,13]`) vs ChatGPT blind (**`71/100`** `[9,15,17,19,11]`) — **Axis 4 exact `19/20` match**, official **`71/100 LOCKED`** (`discovery/discovery_to_review_gate.yaml` untouched pending Round 7 reconciliation).
- **ToT Round 7 Gemini Blind Pre-Commitment (`meta/independent_predictions/tot_round7_gemini_blind.md`)**: Re-scored unified program at **`68/100 LOCKED`** (`-3` vs `71`: `[11, 14, 16, 19, 8]`) with **unanimous `6/6` recommendation for `case_B_SPLIT_INTO_INDEPENDENT_STUDIES`** into 3 independent asset packages (`VORTEX`, `PRISM`, `Meta-ToT`); ChatGPT Round 7 blind response **`PENDING`**.
- **Audit Status**: CPU multi-core (`ProcessPoolExecutor`), **`AST assert == 0`** across `32` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..08`) **`151/151` (100% PASS)**, `59` pre-registered predictions (`10` R6 scored in `results/sprint08/prediction_scorecard_r6.json`), `29` anomalies, `11` ToT runs (`runs_index.jsonl`), `12` prior-art clusters (`literature/atlas_novelty_matrix.md`), `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–07 Condensed Foundation (`6106269` $\to$ `f03cd1a`)
- **Sprints 01–06**: Exact $(f_0,K_0)$ split; `7400` measure-zero PSFG breakpoints + Schur `0.033206 < 0.0625`; fixed-$R=0.032$ radial drift; equal-cov Noise A vs B; SpinQuant Upper-Clip vs Lower-Freeze; SSM (`RN-QAT×EF` `0.485`) vs GRU (`SR-QAT×EF` `0.637`).
- **Sprint 07 (`W1`–`W3`)**: Equal-output-margin shock (`SR_QAT_GRU 0.7856` vs `RN_QAT_GRU 0.2872`, SSM SR slope `0.6800`); toy Binary (`+0.4817`) vs Continuous (`-0.0121`) sign flip & $d=16$ `Quantized_LSTM` (`0.6952`); 7-way `1`-bit ablation (`0.7675`, `+0.4100`); paired $5\times 2$ `BF16/FP64` (`momentum` $I_M=+0.1250$); `W3-A` `|I_PVH|=0.0014` falsification (`HOLONOMY` archived).

---

<!-- AUTO_STATUS_START -->
## 3. Latest Execution Status — Sprint 08 Pure Discovery (`U1` / `U2` / `U3` & `R6-P01..P10` Scorecard)

### U1 — Write-Deficit vs. Retention-Corruption Temporal EF Factorization & 3-Control GRU Shock (`results/sprint08/u1/sprint08_u1_write_hold_factorization.json`)
- **U1-A (`4×5` Error Condition $\times$ EF Window on Confirmation $d=16$ `SSM / GRU / Quantized_LSTM` — `R6-P01`)**:
  - Under **Write-Deficit (`W1N0`)**: Write-Only EF (`E10 - E00`) achieves **`+0.2324`** vs Hold-Only EF (`E01 - E00`) **`+0.0612`** (`3.80x` ratio; `W1N1` `E11_reset - E00 = +0.1497`, `carry - reset = +0.0025`).
  - Under **Pure Hold Disturbance (`W0N1`)**: `0`-bit `SR-QAT` gated hold (`GRU/LSTM` `E00`) beats `RN-QAT` on Binary by **`+0.1405`**, while Hold-Only EF (`E01 - E00`) shifts from **`+0.1637`** (Binary) to **`+0.0607`** (Continuous; diff **`-0.1030`**); exact $\Delta J$ identity error `2.22e-16`.
- **U1-B (3-Control `SR_QAT_GRU` vs `RN_QAT_GRU` Shock Restoration — `R6-P02`)**: Recovery advantage `SR - RN`: Output-matched **`+0.8575`**, State-L2-matched **`+0.0000`**, Relative-matched **`+0.0425`** (min gap `+0.0000`, max wrong-attractor flip ratio **`1260.000x`**).

### U2 — 2D Iso-Memory Compensation Phase Diagram vs. 2026 Baselines (`results/sprint08/u2/sprint08_u2_isomemory_compensation.json`)
- **Exact Bounds & Tangent Noise Limit (`R6-P03..P05`)**: `float64` iso-memory drift `4.04e-14`; undisturbed `External_EF` bound $|p_\phi^\top d_t| \le \frac{\Delta}{2}\|p_\phi\|_1$ has **`0` violations** (`max ratio = 0.9999`); tangent noise $\mathrm{MSE}_{\mathrm{EF}}/(T\sigma_w^2) = 1.0080$.
- **Normal-Contraction $\times$ Tangent-EF Complementarity & 2026 Baselines (`R6-P06, P07`)**: Under oblique normal noise, `$(\lambda=0.5 + \mathrm{EF})$` cuts total 2D MSE by **`60.01x`** vs `$(\lambda=1.0 + \mathrm{EF})$` and cuts tangent MSE by **`20.76x`** vs `0`-bit `RN/SR`. On undisturbed oblique $T=128$ hold, `External_EF` beats `Low_Discrepancy_Dither` (`arXiv:2609.39185`) by **`18.88x`** and `Bounded_Directional_Rounding` (`arXiv:2610.15709`) by **`2.18x`**.

### U3 — Unified EF Operator Isomorphism, 48-Pair BF16 Bootstrap CI, & HOLONOMY Closeout (`results/sprint08/u3/sprint08_u3_bidirectional_mechanism.json`)
- **U3-A (Exact $s_{k+1} = J_k s_k + (I - J_k) r_k$ & Zero-Shot Bidirectional Transfer — `R6-P09`)**: Exact operator residual **`7.25e-16`**; zero-shot `Operator_Isomorphism` sign accuracy **`VORTEX -> PRISM = 1.0000`** (`Naive=0.6667`, `Probe3=0.7917`) & **`PRISM -> VORTEX = 0.6667`** (`Naive=0.5833`, `Probe3=0.4167`).
- **U3-B (Pooled `48`-Pair [`+32` Fresh] $L=8$ `BF16 vs FP64` Bootstrap CI — `R6-P08`)**: `fixed_GD` $\Delta P_{\mathrm{prec}} = -0.1042$; `momentum` **$I_M = +0.0417$ (`95% CI [-0.1250, +0.2083]`)**; `sign_memory` **$I_M = +0.0417$ (`95% CI [-0.1042, +0.1875]`)**.
- **U3-C (HOLONOMY TOST Closeout — `R6-P10`)**: $\|\phi_{UV}(0)-\phi_{VU}(0)\|_2 = 0.0021 \to 0.0021$ at step 16; $\Delta J(16) = +0.00000$, `90% CI [-0.00090, +0.00090]` inside $(-0.02, +0.02)$ (**`TOST p = 0.00e+00`, equivalent=`True`**).

### Sprint 08 R6 Scorecard (`results/sprint08/prediction_scorecard_r6.json` — `10` Scored) & Decision Tree Indication
- **Scorecard**: `CONFIRMED`: `4` | `PARTIALLY_CONFIRMED`: `5` | `FALSIFIED`: `1` | **Decision Tree**: **`case_B_SPLIT_INTO_INDEPENDENT_STUDIES`**.
- **Prior Anomalies (`26`)**: `S03` (`6`), `S04` (`7`), `S05` (`6`), `S06` (`4`), `S07` (`3`); **New in Sprint 08 (`3`)**:
- **`ANOM-S08-U2-01` (`REPRODUCED_ANOMALY`)**: Oblique Iso-Memory Complementarity (Normal Contraction x Tangent EF) & Boundary Separation Against Bounded Directional Rounding / Low-Discrepancy Dither
- **`ANOM-S08-U1-01` (`REPRODUCED_ANOMALY`)**: Temporal EF Factorization De-Confounds Sub-Grid Write-Deficit From Pure Hold Retention-Corruption Across d=16 SSM/GRU/LSTM
- **`ANOM-S08-U3-01` (`REPRODUCED_ANOMALY`)**: Unified EF Operator Isomorphism Bidirectional Transfer, 48-Pair BF16 Rescue Bootstrap CI, & HOLONOMY TOST Closeout
<!-- AUTO_STATUS_END -->

---

## 4. Next Steps (ToT Round 7 Blind Reconciliation Under `meta/track_scope_revision.md` — Official Gate `71/100 LOCKED`)
1. Receive ChatGPT's independent **6-Persona ToT Round 7** blind response and reconcile against Gemini's pre-committed `TOT-R7-S08` record (`68/100 LOCKED`, unanimous `6/6` `case_B_SPLIT_INTO_INDEPENDENT_STUDIES` into `VORTEX`, `PRISM`, and `Meta-ToT` independent asset packages).
