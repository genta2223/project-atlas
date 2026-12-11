# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 56/100 LOCKED` [blind range `56–57`], unlock requires $\ge 85/100$, $\ge 15/20$ all 5 axes, 0 fatal disqualifiers, 2 consecutive new-evidence passes).
> **Last Automated Sync (UTC)**: `2026-12-11T17:42:55+00:00`

---

## 1. Lineage, Unifying Proposition (FRS), & Meta-ToT Blind Reconciliation
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Proposition (FRS)**: Even when current observables match $\mathcal{O}(z_1)=\mathcal{O}(z_2)$, responses under finite horizon $T<\infty$ & finite precision/noise/step budget $E<\infty$ separate: $D_{T,E}(z_1,z_2) > 0$.
- **ToT Round 2 & Round 3 Blind Governance**: Round 2 reconciled at official **`56/100 LOCKED`** (Gemini blind `56` vs ChatGPT blind `57`, 4/5 axes exact integer match; `discovery/discovery_to_review_gate.yaml`). **ToT Round 3 (Post-Sprint 04 `061caec`) Gemini blind pre-commitment locked** (`meta/independent_predictions/tot_round3_gemini_blind.md`, `meta/exploration_ablation.jsonl`: provisional **`67/100 LOCKED`** `[11,10,16,16,14]`, **ATLAS-Core** 3-stage reversal backbone, *QuaRot/SpinQuant* Hadamard upper-clipping vs lower-freeze paradox, pure-BF16 ULP shelf prediction, proposed `S05-1..S05-3`; **ChatGPT Round 3 blind response PENDING**; official gate file kept at `56/100 LOCKED`).
- **Frozen Replication Bundle (`meta/tot_benchmarks/r2_frozen_bundle/`)**: Self-contained `Arm A` (Baseline), `Arm B` (Standard ToT), `Arm C` (6-Persona + Anti-Consensus), `Arm D` (Token-Matched Control) SHA-256 locked in `bundle_manifest.json` + CLI `scripts/log_tot_run.py` ready for fresh-chat anti-drift reruns.
- **Audit Status**: CPU-first (`float64` + `SymPy` + PyTorch `float64`), **`AST assert == 0`** across `20` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..04`) **`80/80` (100% PASS)**, `10` pre-registered predictions, `13` logged anomalies, `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–03 Condensed Foundation (`6106269` $\to$ `709cd28` $\to$ `d552cb0`)
- **Sprint 01–02**: Exact $(f_0,K_0)$ higher-order NTK split; `216`-grid Lyapunov memory-noise Pareto (`10000x` similarity gauge invariance); invertible $C[A,B]z=0, CB[A,B]z=1/8$ & affine $[\widetilde{U}_1,\widetilde{U}_2]$; Sprint 02 technical litmus Spearman L0 `0.030` $\to$ L3 `0.907` (BAcc `0.551` $\to$ `0.924`).
- **Sprint 03 Pure Discovery**: **E1** 2-channel $\ell_2$-vs-$\ell_\infty$ `RANKING_REVERSAL` (`float64` steps `96<97` vs quantized AB frozen / BA step `118`, `4/4` phases); **E2** SR harmonic warm-up lag (`emp 48.4` vs `static 22.8`), structural-vs-quantized diagnostic matrix, `gradient_noise` `96%` escape $\to$ `90%` blow-up; **E3** $\Gamma_0=0$ blindness for `5/6` depths ($m\ge 3$, recall `0.118` vs `k=100` probe `0.941`) + $m=16$ stiffness rebound (`7/9` runs).

---

<!-- AUTO_STATUS_START -->
## 3. Latest Execution Status — Sprint 04 Pure Discovery (`X1` / `X2` / `X3` with Unified ECR)

### X1 — Exact $d=k^2$ Lattice Equivalence Breaking, 2nd Reversal, & Natural MLPs (`results/sprint04/x1/sprint04_x1_equivalence_breaking.json`)
- **X1-A ($d=k^2 \in \{1..256\}$ Lattice-Exact $\|b_C\|_2 \equiv \|b_D\|_2$, `0.0` rounding mismatch)**:
  - Unquantized `float64` trajectories match within `2.22e-16` across all dimensions.
  - **2nd Ranking Reversal Confirmed (`5/5` high-$d$ slices)**: Deterministic fixed-point traps distributed $b_D$ (`QUANTIZATION_TRAP`) while $b_C$ reaches `DURABLE_CAPTURE`; switching to **Stochastic Rounding** flips superiority back to $b_D$, and at $d=256$ $b_D$ captures in **`73.0` steps** — beating BOTH SR $b_C$ (`74.8`) AND unquantized `float64` (`75`) via extensive $O(d)$ Itô variance drift!
- **X1-B (Natural Width-32 ReLU & tanh MLPs, 8D tasks)**: Initial update-to-grid ratio $\chi_{\max}$ strongly predicts quantized Task-C loss reduction (**Spearman $\rho = 0.7148$**); at $\Delta=3.5\times 10^{-3}$, L1-concentrated pretraining retains `0.820` reduction vs L2-distributed `0.825` (overall durable rates: `fixed_q=0.99`, `sr_q=1.00`, `master_ste=1.00`).

### X2 — PSFG Feasibility Gap, Timed Rescue, Causal Sign Reversal, & Clock $\Lambda(T)$ (`results/sprint04/x2/sprint04_x2_precision_stability_window.json`)
- **X2-A (PSFG & Discretization vs Quantization)**: SymPy verified $\lambda_+(16)=260.98, \eta_c(16)=0.00766$. Continuous `DOP853` has `0` rebound; `float64` GD rebounds for $\eta > \eta_c(m)$, while quantization freezes $\eta < \Delta/(4|b_0|)$, creating **`7` exact PSFG slices** with `0/7` fixed-$\eta$ `DURABLE_CAPTURE`.
- **X2-B (Interventions, Scalar LR-Decay Failure, & True Causal Sign Reversal at $m=16$)**: Inside PSFG ($b_0=0.004, \Delta=10^{-3}$), `DURABLE_CAPTURE` rises from `none=0.00` / `stationary_noise=0.58` to **`timed_noise=0.91`**, **`SR=1.00`**, & **`adam=1.00`**, whereas scalar 2-stage LR decay fails (`0.00`) due to a newly discovered **secondary shelf $a_{\mathrm{stall}}^m \approx \exp(-\Delta m^3/4)$** vs first-impact blow-up! Stationary noise exhibits **True Causal Sign Reversal**: $\Delta P_{\mathrm{durable}} = +0.58$ ($b_0=0.004$) vs **`-0.34`** ($b_0=0.25$).
- **X2-C (Intrinsic Growth Clock $\Lambda(T) = \sum_{k<T} 2\eta_b a_k^m$)**: Collapses across-schedule escape variation from physical-step CV `0.571` down to $\Lambda$-clock CV **`0.025` (`23.2x` collapse)** onto exact $H_5-H_1 = 1.2833$.

### X3 — Learned Switching SSM ($d=4,8$), $2\times 2$ Precision, & $O(d)$ Rotation Breaking (`results/sprint04/x3/sprint04_x3_learned_ssm_transfer.json`)
- **X3-A (2-Slot Selective Copy, $T=16,32 \to$ Held-Out $T=64$)**: `20` learned SSMs develop spontaneous non-normality in $A_1$ (`2.764`). At held-out $T=64$ ($d=8$), `float64` eval recall is `0.919`; under quantized eval $\Delta=0.10$, **QAT-trained SSMs beat `float64`-trained SSMs (`0.897` vs `0.746`)**.
- **X3-B ($O(d)$ Orthogonal Rotation Equivalence Breaking)**: Haar/Hadamard rotations preserve `float64` outputs within `3.39e-14`, yet fracture quantized QAT recall (`Identity 0.895 -> Haar 0.805`, max spread **`0.390`**, MSE ratio up to **`5.43x`**), proving QAT aligns memory slots with the $\ell_\infty$ coordinate lattice!

### Cumulative Anomaly Registry (`discovery/anomaly_registry.jsonl` — `13` Entries)
- **`ANOM-S03-E1-01` (`RANKING_REVERSAL_CONFIRMED`)**: l2-vs-l_inf Precision-Induced History Ranking Reversal (Gamma_AB > Gamma_BA Inverted by Quantization)
- **`ANOM-S03-E1-03` (`EXPLAINED_BY_EXISTING_THEORY`)**: Logarithmic Floating-Point Mantissa (float16) Rescues Small Gates Trapped by Uniform Fixed-Point Delta=1e-3
- **`ANOM-S03-E2-01` (`THEORY_DEVIATION`)**: Early Feature-Build Transient (a_k < 1) Adds Systematic Positive Lag Over Static Harmonic Escape Law
- **`ANOM-S03-E2-02` (`RANKING_REVERSAL_CONFIRMED`)**: History-Dependent Optimal Noise-Direction Reversal & Post-Escape Quartic Blow-Up Under Large Multiplicative/Over-Noise
- **`ANOM-S03-E3-01` (`METRIC_BLINDNESS_CONFIRMED`)**: Complete False-Negative Collapse of Gamma_0 and K_dot_0 for Response Depth d_resp = m >= 3
- **`ANOM-S03-E3-02` (`UNEXPECTED_ANOMALY`)**: Taylor Visibility Divergence (T_vis ~ ln m) & Discrete-Step Post-Convergence Limit-Cycle Rebound at Depth m = 16
- **`ANOM-S04-X1-01` (`RANKING_REVERSAL_CONFIRMED`)**: Rounding-Rule Second Ranking Reversal & Super-Continuous Ito Acceleration in High-d Lattice-Equivalent Gates (d=k^2)
- **`ANOM-S04-X1-02` (`REPRODUCED_ANOMALY`)**: Spontaneous Gradient-Concentration Sensitivity (chi_max & d_{eff,inf}) in Natural ReLU/tanh MLPs Under Quantized GD
- **`ANOM-S04-X2-01` (`REPRODUCED_ANOMALY`)**: Precision-Stability Feasibility Gap (PSFG): Empty Fixed-eta Window Bridged by Timed Noise, SR, and Adam
- **`ANOM-S04-X2-02` (`RANKING_REVERSAL_CONFIRMED`)**: True Causal Sign Reversal of Stationary Rescue Noise (Delta P_durable > 0 vs < 0) & Intrinsic Growth Clock Lambda(T) Collapse
- **`ANOM-S04-X3-01` (`REPRODUCED_ANOMALY`)**: Coordinate-Basis Fragility of Learned QAT Switching SSMs Under Exact Orthogonal Rotation U in O(d)
- **`ANOM-S04-X3-02` (`REPRODUCED_ANOMALY`)**: VORTEX Escape-Capture-Retention Duality: Switching Order Separates Transient Decodability from Noisy Terminal Retention
- **`ANOM-S04-X2-03` (`UNEXPECTED_ANOMALY`)**: Failure of Scalar Step-LR Decay Inside Deep PSFG: Secondary Shelf Freeze exp(-Delta*m^3/4) vs First-Impact Blow-Up
<!-- AUTO_STATUS_END -->

---

## 4. Next Steps (Post-Sprint 04 Blind Gate Re-Evaluation — Still `LOCKED`)
1. Receive & reconcile **ChatGPT ToT Round 3 Blind Response** against Gemini's pre-committed `67/100 LOCKED` record (`meta/independent_predictions/tot_round3_gemini_blind.md`), then update official `discovery_to_review_gate.yaml` and launch Sprint 05 (`S05-1..S05-3`).
2. Execute fresh-chat `Arm A..D` replication trials (`t01..t03`) using `meta/tot_benchmarks/r2_frozen_bundle/` and register via `scripts/log_tot_run.py`.
