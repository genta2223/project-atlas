# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`) + Mirrored to `G:\マイドライブ\project-atlas`
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 75/100 LOCKED` [Round 5 blind range `75–85`], unlock requires $\ge 85/100$, $\ge 15/20$ all 5 axes, 0 fatal disqualifiers, 2 consecutive new-evidence passes).
> **Last Automated Sync (UTC)**: `2026-12-12T11:25:54+00:00`

---

## 1. Unifying Core (Selective State Mobility & Internalization of Error Compensation) & ToT Round 5
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Unifying Core**: **Selective State Mobility & Internalization of Error Compensation** — finite-precision systems trade sub-grid mobility against protected memory stability; low-cardinality discrete symbols internalize error compensation into `0`-bit nonlinear restoring basins, whereas dense/continuous manifolds and unobservable histories require external persistent auxiliary bits (`Error Feedback` / `1-bit history` / `moments`).
- **ToT Round 5 Official Gate & Round 6 Gemini Blind Pre-Commitment**: Official gate is **`75/100 LOCKED`** (`discovery/discovery_to_review_gate.yaml`, Round 5 reconciled `75–85`). For Sprint 07 (`f03cd1a`), **ToT Round 6 Gemini blind record is pre-committed (`meta/independent_predictions/tot_round6_gemini_blind.md`: provisional `79/100 LOCKED` `[13,16,18,19,13]` — Axis 5 honestly deducted `14->13` on `W3-A` falsification, ChatGPT Round 6 blind response `PENDING`)**.
- **Audit Status**: CPU multi-core (`ProcessPoolExecutor`, `float64` + `SymPy` + PyTorch `float64` + strict layerwise IEEE `bfloat16`), **`AST assert == 0`** across `29` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..07`) **`134/134` (100% PASS)**, `49` pre-registered predictions (`12` R5 scored in `results/sprint07/prediction_scorecard_r5.json`), `26` logged anomalies, `9` ToT runs (`runs_index.jsonl`), `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–06 Condensed Foundation (`6106269` $\to$ `62294c9`)
- **Sprints 01–05**: Exact $(f_0,K_0)$ higher-order NTK split; `216`-grid Lyapunov Pareto; invertible $C[A,B]z=0, CB[A,B]z=1/8$; $\ell_2$-vs-$\ell_\infty$ & $d=k^2$ 2nd Reversal (fixed-$R=0.032$ radial drift `+4.00`); equal-cov Noise A vs B (`0.000` vs `0.858`); SpinQuant Upper-Clip (`0.8290>0.8150`) vs Lower-Freeze (`0.8995>0.8755`).
- **Sprint 06 (`Z1`–`Z3`)**: Same-rollout $J=P(A\cap R)$ conflict: SSM (`RN-QAT×EF` `0.485` > `SR-QAT×SR` `0.276`) vs GRU (`RN-QAT` staircase collapse `0.058` vs `SR-QAT×EF` `0.637`); `4/4` exact `0.0`-`I0` counterexamples, Pooled (`I0 0.850`) vs Within-Condition (`I1 0.792, I3 0.829 > I0 0.780`), commutative LTI null pruning (`0.287 >= 0.194`); `7400` measure-zero PSFG breakpoints + exact Schur `0.033206 < 0.0625`.

---

<!-- AUTO_STATUS_START -->
## 3. Latest Execution Status — Sprint 07 Pure Discovery (`W1` / `W2` / `W3` & `R5-P01..P12` Scorecard)

### W1 — Causal Verification of Internal State Restoration & SSM SR Growth (`results/sprint07/w1/sprint07_w1_causal_restoration.json`)
- **W1-A (Controlled Perturbations, Output-Margin Shock, & Causal Jacobian Intervention — `R5-P01..P03`)**:
  - Post-perturbation output ratio $o_{16}/o_0$ ($\varepsilon/\Delta\in\{0.5,1.0\}$): **`SR_QAT_GRU = 0.2528`** vs `RN_QAT_GRU = 0.4116` and `SR_QAT_SSM = 0.0789`.
  - **Margin-Equalized Output Shock (`|c_0 * delta_h| == 0.24 > 0.18` tolerance)**: Knocking *every* model outside $\pm 0.18$ by the exact same output margin, `SR_QAT_GRU` actively pulls trajectories back inside $\pm 0.18$ (`SR=0.7856`, `f64=1.0000`) vs `RN_QAT_GRU` (`SR=0.2872`, `f64=0.4075`).
  - **Causal Jacobian Contraction Neutralization**: Lifting contracting singular values ($<0.985$) along the fixed reference trajectory $h_t$ drops `SR_QAT_GRU` survival **`0.8250 -> 0.7150`** (`drop = +0.1100`).
- **W1-B (Linear SSM SR Error Growth Law — `R5-P04`)**: Across $T\in\{16,32,64,128\}$, SR state-error variance grows with sub-Brownian log-log exponent **`alpha_16_128 = 0.7501`**, **`alpha_32_128 = 0.6800`** ($<1.0$, damped Lyapunov saturation).

### W2 — Internalization of Error Compensation Crossover (`results/sprint07/w2/sprint07_w2_compensation_crossover.json`)
- **W2-A (Minimal Exact Phase Diagram — `R5-P05, P06`)**: At $T=128, \kappa=0.5$, `0`-bit Internal Nonlinear Restoration $F_N(h)=h+\kappa h(1-h^2)$ beats External Error Feedback on **Binary ($K=2$) by `+0.4817`**, then **strictly reverses sign** on **8-ary (`+0.0975`)** and **Continuous Uniform (`-0.0121`, MSE ratio `0.69x`)**!
- **W2-B (Dimension-Matched $d=16$ `SSM` / `GRU` / New `Quantized_LSTM` — `R5-P07, P12`)**:
  - On `Binary_Discrete`, `0`-aux-bit `SR-QAT` gated models (`GRU J=0.7371`, **`LSTM J=0.6952`**) outperform `0`-aux-bit linear `SSM` (`0.5094`).
  - Across all 3 $d=16$ architectures, **External Error Feedback's joint-$J$ gain over best `0`-bit QAT rises from `+0.2394` (Binary) to `+0.2135` (Continuous; diff `-0.0259`)**; new `Quantized_LSTM` ($c_t\in\mathbb{R}^8, h_t\in\mathbb{R}^8$) replicates `GRU`'s continuous `SR-QAT + EF` leap (`RN=0.0688 -> SR=0.1761 -> SR+EF=0.3913`; max $|C_{AR}|=0.15620$).

### W3 — Online Rank-2 Gradient×State×History, 7-Way 1-Bit Ablation, & $5\times 2$ BF16/FP64 Factorial (`results/sprint07/w3/sprint07_w3_parameter_state_history_integration.json`)
- **W3-A (True Online Rank-2 Adapter Gradient $\times$ Live Quantized State $\times$ `UV/VU` Order — `R5-P11`)**: Executing actual online gradient updates on $\phi$ while holding Slot A in quantized $h_t$ yields max quantized order gap **`|J_UV - J_VU| = 0.0000`**, 3-way interaction **`|I_PVH| = 0.0014`** (frozen-adapter negative control `A = 0.2167`).
- **W3-B (7-Way 1-Bit History Ablation — `R5-P09, P10`)**: `actual_history_bit` minimax **`0.7675`** beats `const_0/1`, `independent_random`, and `shuffled_history_bit` (`0.3575`, gain **`+0.4100`**), beats `reset_every_step` (`0.0825`, gain **`+0.6850`**), and matches `oracle_bit` (`diff = 0.0425`).
- **W3-C (Optimizer-Deconfounded $5\times 2$ `Optimizer × BF16/FP64` Factorial on $L=8$ MLPs, `6,657` params — `R5-P08`)**:
  - Within-optimizer precision gap $\Delta P_{\mathrm{prec}}(M) = P_{\mathrm{BF16}}(M) - P_{\mathrm{FP64}}(M)$ & interaction $I_M = \Delta P_{\mathrm{prec}}(M) - \Delta P_{\mathrm{prec}}(\text{fixed})$:
  - `fixed_GD` (`0` aux bits): `FP64=0.3125 -> BF16=0.1875` (**$\Delta P_{\mathrm{prec}} = -0.1250$**); `normalized_GD` (`0` bits): `$\Delta P_{\mathrm{prec}} = -0.0625$`.
  - `sign_memory` (`6,657` bits = `1`b/p): `FP64=0.5625 -> BF16=0.5000` (`$\Delta P_{\mathrm{prec}} = -0.0625$`, **$I_M = +0.0625$**); `momentum` (`106,512` BF16 bits): `$\Delta P_{\mathrm{prec}} = +0.0000$`, **$I_M = +0.1250$**; `Adam` (`213,024` BF16 bits): `FP64=1.0000 -> BF16=0.9375` (`$\Delta P_{\mathrm{prec}} = -0.0625$`, **$I_M = +0.0625$**).

### Sprint 07 R5 Scorecard (`results/sprint07/prediction_scorecard_r5.json` — `12` Scored) & New Anomalies (`26` Total)
- **Scorecard**: `CONFIRMED`: `7` | `PARTIALLY_CONFIRMED`: `3` | `FALSIFIED`: `2`.
- **Prior Anomalies (`23`)**: `S03` (`6`), `S04` (`7`), `S05` (`6`), `S06` (`4`); **New in Sprint 07 (`3`)**:
- **`ANOM-S07-W1-01` (`REPRODUCED_ANOMALY`)**: Causal Verification of SR-QAT GRU Internal Contraction & Sub-Brownian Lyapunov Saturation of SSM SR Error
- **`ANOM-S07-W2-01` (`RANKING_REVERSAL_CONFIRMED`)**: Internalization of Error Compensation Crossover: 0-Bit Nonlinear Restoration Wins on Binary Memory While External Error Feedback Wins on Continuous Memory (Minimal Model & d=16 SSM/GRU/LSTM)
- **`ANOM-S07-W3-01` (`REPRODUCED_ANOMALY`)**: Optimizer-Deconfounded 5x2 BF16/FP64 Factorial Interaction, 7-Way 1-Bit History Ablation, & True Rank-2 Gradient×State×History Coupling
<!-- AUTO_STATUS_END -->

---

## 4. Next Steps (ToT Round 6 Blind Reconciliation — Official Gate Untouched at `75/100 LOCKED`)
1. **ToT Round 6 Status**: Gemini blind pre-commitment locked (`79/100 LOCKED` `[13,16,18,19,13]`; proposes `S08-V1` Pure-Hold Phase cardinality crossover & `S08-V2` 1–2 step freeze-boundary $I_{\mathrm{PVH}}$ test / formal 2-axis purification); awaiting ChatGPT blind Round 6 response for unblinding & Sprint 08 execution.
