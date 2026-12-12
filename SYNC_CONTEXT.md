# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 73/100 LOCKED` [Round 4 blind range `73–79`], unlock requires $\ge 85/100$, $\ge 15/20$ all 5 axes, 0 fatal disqualifiers, 2 consecutive new-evidence passes).
> **Last Automated Sync (UTC)**: `2026-12-12T09:42:15+00:00`

---

## 1. Lineage, Unifying Proposition (FRS / Selective State Mobility), & ToT Round 4 Reconciliation
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Unifying Backbone**: **Selective State Mobility** under **Future Response Separation (FRS)** — in quantized learning & recurrent systems, sub-grid mobility unlocks small-signal adaptation while risking long-horizon retention diffusion unless controlled by persistent auxiliary memory or selective nonlinear/state gating.
- **ToT Round 4 Reconciled & Round 5 Gemini Blind Pre-Commitment**: Round 4 reconciled at official **`73/100 LOCKED`** (`meta/tot_round4_blind_comparison.md`: Gemini `79` vs ChatGPT `73`; `discovery/discovery_to_review_gate.yaml` kept at `73/100 LOCKED`, prior-art boundaries in `literature/atlas_novelty_matrix.md`). **ToT Round 5 (Post-Sprint 06 `62294c9`) Gemini blind pre-commitment locked** (`meta/independent_predictions/tot_round5_gemini_blind.md`, `meta/exploration_ablation.jsonl`: provisional **`85/100`** `[15,16,18,19,17]` **Pass 1/2 Candidate — STILL STRICTLY `LOCKED`**, highlighting Linear SSM vs Nonlinear GRU `SR-QAT×EF` inversion, `0`-bit$\to$`1`-bit BF16 information threshold, Unlock-Bias guard, & CPU-parallel `S07-W1..W3`; **ChatGPT Round 5 blind response PENDING**).
- **Audit Status**: CPU-first (`float64` + `SymPy` + PyTorch `float64` + strict layerwise IEEE `bfloat16`), **`AST assert == 0`** across `26` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..06`) **`117/117` (100% PASS)**, `37` pre-registered predictions (`13` R4 scored in `results/sprint06/prediction_scorecard_r4.json`), `23` logged anomalies, `7` logged ToT runs (`runs_index.jsonl`), `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–05 Condensed Foundation (`6106269` $\to$ `4dcccba`)
- **Sprints 01–04**: Exact $(f_0,K_0)$ higher-order NTK split; `216`-grid Lyapunov Pareto (`10000x` similarity invariance); invertible $C[A,B]z=0, CB[A,B]z=1/8$; $\ell_2$-vs-$\ell_\infty$ & $d=k^2$ **2nd Ranking Reversal** (`73.0 < 75`); `7` PSFG slices, Causal Sign Reversal (`+0.58` vs `-0.34`), clock $\Lambda(T)$ `23.2x` CV collapse.
- **Sprint 05 (`Y1`–`Y3`)**: Fixed-norm $R=0.032$ SR speedup isolated to deterministic radial drift (`+4.00` vs SR `+1.97`); equal-covariance Noise A vs B (`0.000` vs `0.858`); $\Pi_{\mathrm{depth}}=\Delta m^3$ shelf ($R^2=0.9441$); static 2-DOF `C3=0.00` vs closed-loop 1-DOF `C2/C5a=1.00` on 2D gate; Calibration-SpinQuant Upper-Clip (`0.8290>0.8150`) vs Lower-Freeze (`0.8995>0.8755`).

---

<!-- AUTO_STATUS_START -->
## 3. Latest Execution Status — Sprint 06 Pure Discovery (`Z1` / `Z2` / `Z3` & `R4-P01..P13` Scorecard)

### Z1 — Same-System Adaptation–Retention Conflict & $2\times 2$ `RN-QAT` vs `SR-QAT` (`results/sprint06/z1/sprint06_z1_selective_state_mobility.json`)
- **Held-Out Confirmation Split (10 seeds/arch, $T=64, \Delta=0.12$, exact same-trial $J = P(A \cap R)$)**:
  - **Linear Switching SSM ($d=8$) — Irreducible SR Diffusion Solved by Error Feedback (`R4-P01, P03, P04` Confirmed)**: `RN-QAT×RN` freezes micro-adaptation (`R=0.527, A=0.292, J=0.132`); switching to `SR` boosts $A$ while diffusing $R$ (`RN-QAT×SR`: `R=0.410, A=0.598, J=0.256`), and **even `SR-QAT×SR` cannot stop linear random-walk retention loss (`R=0.423, A=0.623, J=0.276`)**. By contrast, **`RN-QAT × Error Feedback` leaps to `J=0.485`** (beating `Oracle Phase Switch` `0.409` and matching `float64`-trained `0.457`!; `Label-Free Switch` `0.233`).
  - **Nonlinear Gated GRU ($d=16$) — Surprise `SR-QAT` Smoothness & `SR-QAT + Error Feedback` Synergy (`R4-P01` Partially Falsified, `R4-P04` Confirmed!)**: `float64`-trained GRU reaches `J=0.892`. `RN-QAT` overfits discrete step corners (collapsing on `SR` eval `J=0.050`, `float64` eval `0.057`, and `RN-QAT+EF` `0.058`), **WHEREAS `SR-QAT` regularizes smooth nonlinear gate attractors (`SR-QAT×SR`: `R=0.594 >= 0.575`, `A=0.548`, `J=0.326`), and combining `SR-QAT × Error Feedback` leaps to `J=0.637`**!

### Z2 — Exact $\chi_{\mathrm{active}}$ Counterexamples, Within-Condition/LOFO `I0..I3`, & Linear Noise Control (`results/sprint06/z2/sprint06_z2_predictor_information_limit.json`)
- **Z2-A (`R4-P05` CONFIRMED)**: All `4/4` minimal counterexamples (`CE1` curvature overshoot, `CE2` future coupling, `CE3` equal-covariance kurtosis, `CE4` hidden momentum buffer) have **`0.0` `I0` discrepancy** while separating convergence from trap/divergence.
- **Z2-B (Pooled vs Within-Condition Crossover — `R4-P06, P08` CONFIRMED, `R4-P07` FALSIFIED)**: Across `180` deep MLP runs, `I0` `chi_active_exact` wins **Pooled** ranking (`0.850` > `I1 F_Q 0.746`), **but WITHIN fixed `(precision, depth)` cells, directional `I1` (`D_Q=0.786, F_Q=0.792`) and `I3` (`probe5=0.794, probe20=0.829`) overtake `chi_active_exact` (`0.780`)**. 3-Family zero-shot `LOFO` mean Spearman $\rho = 0.629$ (`I2` heuristic `0.412` lost to `chi_active` `0.535` on `Z1` joint $J$).
- **Z2-C (Honest Null De-Confounding of Noise-Order Spread — `R4-P09` CONFIRMED)**: Matched-spectrum **Commutative Diagonal LTI** ($[A_0,A_1]=0$, normal) produced window spread **`E_linear = 0.287` $\ge$ Learned Non-Normal SSM `E_total = 0.194`** (`E_excess = -0.093`). Per Novelty Matrix Rule #2, `Y3-C`'s window spread is **reclassified as standard LTI exponential forgetting**!

### Z3 — Pointwise/Schur Audit, Pure-BF16 Memory Bits (`M0..M5`), & 1-Bit Hidden History (`results/sprint06/z3/sprint06_z3_control_information_memory.json`)
- **Z3-A (`R4-P12` CONFIRMED)**: Audited all **`7400` measure-zero breakpoints & endpoints** under both `nearest-even` and `half-away-from-zero` (`0` escapes; `PSFG_POINTWISE_AND_INTERVAL_VERIFIED=True`). SymPy verified exact Schur bound $(2-257\eta_a)/(4-2\eta_a)$, giving static `C3` ceiling **`0.033206 < 0.0625`** (`0/32,000` 2D pairs).
- **Z3-B (Strict Layerwise Pure-BF16 Deep MLPs $L=8$ across 8D + $\mathbb{Z}_{17}$ — `R4-P11, P13` CONFIRMED)**: Relative to `FP64_Reference` (`0.3125`), **all 0-bit controllers stay negative** (`M0` `-0.1250`, **`M2` GradNorm `-0.0625`** — proving 0-bit scalar feedback fails on heterogeneous 8-layer networks!), whereas **1-bit Sign Memory `M3` flips positive (`+0.1875`, durable `0.5000`)**, `8`-bit EF `M4` recovers FP64 (`+0.0000`), `16`-bit BF16 Momentum `M5a` reaches `0.6250`, and `32`-bit **Pure-BF16 Adam `M5b` reaches `0.9375` ($\Delta P_8 = +0.6250$)**!
- **Z3-C (`R4-P10` CONFIRMED)**: At exact $\mathcal{O}(z_1)=\mathcal{O}(z_2)=0.0$, all memoryless randomized policies obey minimax $\le 0.2475$ ($\le 0.50$), while **1-bit persistent auxiliary memory achieves minimax `0.7600`**!

### Sprint 06 R4 Scorecard (`results/sprint06/prediction_scorecard_r4.json` — `13` Scored) & New Anomalies (`23` Total)
- **Scorecard**: `CONFIRMED`: `9` (`R4-P03..P06, P08, P10..P13`) | `CONFIRMED_NULL_EXPLANATION`: `1` (`R4-P09`) | `PARTIALLY_CONFIRMED`: `1` (`R4-P02`) | `PARTIALLY_FALSIFIED_ARCHITECTURE_SPLIT`: `1` (`R4-P01`) | `FALSIFIED`: `1` (`R4-P07`).
- **Prior Anomalies (`19`)**: `ANOM-S03-*` (`6`), `ANOM-S04-*` (`7`), `ANOM-S05-*` (`6`); **New in Sprint 06 (`4`)**:
- **`ANOM-S06-Z1-01` (`RANKING_REVERSAL_CONFIRMED`)**: Same-System Adaptation–Retention Conflict & 2x2 SR-QAT De-Confounding Across Switching SSM and Nonlinear GRU
- **`ANOM-S06-Z2-01` (`METRIC_BLINDNESS_CONFIRMED`)**: Exact Information Boundary of Undirected Grid Metrics (chi_active / chi_max): 4 Exact Counterexamples & Pooled-vs-Within-Condition Crossover
- **`ANOM-S06-Z2-02` (`EXPLAINED_BY_EXISTING_THEORY`)**: Causal Decomposition of VORTEX Noise-Order Window Effect Against Commutative Diagonal LTI & Normal Switching Controls
- **`ANOM-S06-Z3-01` (`REPRODUCED_ANOMALY`)**: Persistent Auxiliary Memory Bit Hierarchy on Deep Pure-BF16 MLPs (L=8, 8D + Z_17) & Measure-Zero PSFG / Exact Schur Proof
<!-- AUTO_STATUS_END -->

---

## 4. Next Steps (ToT Round 5 Blind Reconciliation — Official Gate `73/100 LOCKED`, Gemini Provisional `85/100` Pass 1/2 Candidate `STILL LOCKED`)
1. Receive & reconcile **ChatGPT ToT Round 5 Blind Response** against Gemini's pre-committed `85/100` (`PASS_1_OF_2_CANDIDATE_STILL_LOCKED`) record (`meta/independent_predictions/tot_round5_gemini_blind.md`), update official `discovery_to_review_gate.yaml` (keeping Paper Mode `LOCKED` until 2 consecutive passes & `DQ-01..DQ-10` audit), and launch CPU-parallelized Sprint 07 (`S07-W1..W3`: `LSTM`/`KV-Attention` replication, GRU staircase Jacobian anatomy, & 23-anomaly triage).
