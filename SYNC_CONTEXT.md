# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 65/100 LOCKED` [Round 3 blind range `65–67`], unlock requires $\ge 85/100$, $\ge 15/20$ all 5 axes, 0 fatal disqualifiers, 2 consecutive new-evidence passes).
> **Last Automated Sync (UTC)**: `2026-12-11T18:44:22+00:00`

---

## 1. Lineage, Unifying Proposition (FRS), & ToT Round 3 Blind Reconciliation
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Proposition (FRS)**: Even when current observables match $\mathcal{O}(z_1)=\mathcal{O}(z_2)$, responses under finite horizon $T<\infty$ & finite precision/noise/step budget $E<\infty$ separate: $D_{T,E}(z_1,z_2) > 0$.
- **ToT Round 3 Reconciled & Round 4 Gemini Blind Pre-Commitment**: Round 3 reconciled at official **`65/100 LOCKED`** (`meta/tot_round3_blind_comparison.md`: Gemini `67` `[11,10,16,16,14]` vs ChatGPT `65` `[9,10,16,16,14]`, 4/5 exact integer axis match 2nd round in a row; `discovery/discovery_to_review_gate.yaml` kept at `65/100 LOCKED`). **ToT Round 4 (Post-Sprint 05 `4dcccba`) Gemini blind pre-commitment locked** (`meta/independent_predictions/tot_round4_gemini_blind.md`, `meta/exploration_ablation.jsonl`: provisional **`79/100 LOCKED`** `[13,14,18,18,16]`, Open-Loop vs Closed-Loop Feedback theorem, SR Optimization-Rescue vs Recurrent-Diffusion duality, honest pivot to $\chi_{\mathrm{active}}$, proposed `S06-Z1..Z3`; **ChatGPT Round 4 blind response PENDING**).
- **Frozen Replication Infrastructure (`meta/tot_benchmarks/`)**: `Arm A..D` frozen prompts (`r2_frozen_bundle/bundle_manifest.json`) + `runs_index.jsonl` (`5` blind runs logged via `scripts/log_tot_run.py`).
- **Audit Status**: CPU-first (`float64` + `SymPy` + PyTorch `float64` + IEEE `bfloat16`), **`AST assert == 0`** across `23` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02..05`) **`100/100` (100% PASS)**, `24` pre-registered predictions (`14` scored in `results/sprint05/prediction_scorecard.json`), `19` logged anomalies, `0` `.tex`/`.pdf` files.

---

## 2. Sprints 01–04 Condensed Foundation (`6106269` $\to$ `709cd28` $\to$ `d552cb0` $\to$ `061caec`)
- **Sprints 01–03**: Exact $(f_0,K_0)$ higher-order NTK split; `216`-grid Lyapunov Pareto (`10000x` similarity invariance); invertible $C[A,B]z=0, CB[A,B]z=1/8$; Sprint 02 litmus Spearman L0 `0.030` $\to$ L3 `0.907`; Sprint 03 $\ell_2$-vs-$\ell_\infty$ `RANKING_REVERSAL` (`4/4` phases), `gradient_noise` `96%` escape $\to$ `90%` blow-up, $\Gamma_0=0$ blindness for $m\ge 3$ (recall `0.118`) + $m=16$ stiffness rebound.
- **Sprint 04 (`X1`–`X3`)**: $d=k^2\in\{1..256\}$ lattice-exact $\|b_C\|_2=\|b_D\|_2$ **2nd Ranking Reversal** under SR (`73.0 < 75` float64 steps); `7` PSFG slices bridged by SR/Adam (`1.00`) & Timed Noise (`0.91`) while scalar 2-stage LR decay failed (`0.00`), True Causal Sign Reversal (`+0.58` vs `-0.34`), growth clock $\Lambda(T)$ `23.2x` CV collapse; learned QAT SSM $O(d)$ rotation fracture (`0.895 -> 0.805`, MSE up to `5.43x`).

---

<!-- AUTO_STATUS_START -->
## 3. Latest Execution Status — Sprint 05 Pure Discovery (`Y1` / `Y2` / `Y3` & `P01..P14` Scorecard)

### Y1 — Fixed-Norm SR Causal Split, Non-Convex Falsification, & Moment-Matched Separation (`results/sprint05/y1/sprint05_y1_moment_matched_rounding.json`)
- **Y1-A (Fixed Norm $R=0.032$, `0.0` initial grid error — `P01..P03` CONFIRMED, `P14` FALSIFIED)**:
  - Under fixed $\Delta=10^{-3}$ (Regime B), relative Itô drift $D_{\mathrm{rel}}$ grows `8.39x` as $\sqrt{d}$ (`2.01e-04` $\to$ `1.69e-03`), keeping SR distributed capture **`+1.97` steps** faster than `float64` (`73.03` vs `75.0`). Under scaled $\Delta_d \propto d^{-1/2}$ (Regime C), speedup saturates (`+0.14` $\to$ `+0.03`).
  - **5-Way Causal Isolation**: Zero-randomness **Deterministic Radial Drift** achieves `+4.00` steps (`203.2%` attribution). **Surprise (`P14` Falsified)**: On lattice-exact signed non-convex gates $f_2=a^2\sum c_i b_i^2$ ($c_i=\pm 1$, even from $S_0=0$), SR STILL accelerates (`+0.89` steps at $d=128$ vs convex `+0.92`) because gradient amplification breaks $+ / -$ variance symmetry after step 1!
- **Y1-B (Moment-Matched NRG Breakdown — `P04` CONFIRMED)**: Zero-mean, identical-variance ($\sigma^2=(0.2\Delta)^2=4\times 10^{-8}$) bounded Noise A vs sparse-impulse Noise B separates durable capture **`0.000` vs `0.858`** on trapped $b_0=0.002$.

### Y2 — Universal $\Pi_{\mathrm{depth}}$ Shelf, Control Hierarchy (`C0..C6`), & Deep BF16 MLPs (`results/sprint05/y2/sprint05_y2_control_rank_precision_shelf.json`)
- **Y2-A ($\Pi_{\mathrm{depth}}=\Delta m^3$ & Pure IEEE `bfloat16` — `P05`, `P13` CONFIRMED)**: Reduced upstream shelf $a_{\mathrm{stall}}^m$ collapses onto $\exp(-\Pi_{\mathrm{depth}}/(4\alpha))$ with **$R^2 = 0.9441$** ($m\ge 8$). Pure IEEE `bfloat16` (7-bit mantissa, zero master weights) spontaneously traps fixed-scalar GD at $m\ge 16$ ($a=0.5781$), while pure-BF16 Adam achieves `DURABLE_CAPTURE` across all $m\in\{2..32\}$.
- **Y2-B (Exact Interval Proof & Control Hierarchy — `P07` CONFIRMED, `P06` PARTIALLY FALSIFIED)**:
  - Hybrid analytic + piecewise-affine breakpoint partition over $\eta\in[10^{-4}, 0.25]$ (`7337` exact intervals, certified fraction **`1.000000`**) certifies **`0` `DURABLE_CAPTURE` sub-intervals (`PSFG_INTERVAL_VERIFIED=True`)**.
  - **Major Surprise (`P06` Falsification)**: Static 2-DOF block-diagonal `C3 = diag(eta_a, eta_b)` **FAILS (`0.00`)** due to algebraic ceiling $\max_{\eta_a}[a_{\mathrm{stall}}^m(2-257\eta_a)/4]=0.0320 < 0.0625$, whereas closed-loop 1-DOF **C2 Grad-Norm (`1.00`)** and **C5a Momentum (`1.00`)** SUCCEED alongside RMSProp/Error-Feedback/Master/Adam/SR (`1.00`), while open-loop time schedules C0/C1 poly/cosine all score `0.00`!
- **Y2-C (Deep Natural ReLU/SiLU MLPs $L\in\{2,4,6,8\}$ — `P08` PARTIALLY CONFIRMED)**: Breaks Sprint 04 `L=2` saturation: pure-BF16 scalar GD durability collapses from **`0.80` ($L=2$) $\to$ `0.30` ($L=8$)** while pure-BF16 Adam retains **`1.00`** (`INT8` $\Delta=6\times 10^{-3}$ freezes at `0.00`). Predictor Spearman vs reduction: `$\chi_{\mathrm{active}}$=0.903` > `probe20=0.710` > `grad_norm0=0.507` > `-$\Pi_{\mathrm{shelf}}$=0.223`.

### Y3 — SpinQuant Crossover, Bidirectional Gramian, & Noise-Order Holonomy (`results/sprint05/y3/sprint05_y3_cross_track_adversarial_transfer.json`)
- **Y3-A (Learned SSM SpinQuant 2x2 Crossover & SR Twist — `P09` PARTIAL, `P10` CONFIRMED+TWIST)**: On held-out $T=64$ (disjoint $T=32$ calibration), **Calibration-SpinQuant** beats Identity in **Upper-Clipping** (`0.8290` > `0.8150`) but **LOSES to QAT Identity in Lower-Freeze** (`0.8995` > `0.8755`, Hadamard `0.8715`; Re-QAT `0.9560`; Covariant $Q_U$ diff `8.67e-18`). Switching RN $\to$ SR re-inverts `9` rotation pairs (`Hadamard SR 0.3404 > Identity SR 0.3382`) **while collapsing absolute 64-step recurrent recall (`~0.90 -> ~0.34`) via SR random-walk diffusion**!
- **Y3-B (Zero-Leakage 20-Step VORTEX$\to$PRISM Gramian — `P11` PARTIAL)**: Propagated Gramian estimator (**Spearman $\rho=0.6471$**, NSR `0.5972`) beats $t=0$ grad norm (`0.3857`) and 20-step loss drop alone (`0.5816`), trailing static `$\chi_{\max}$` (`0.8327`).
- **Y3-C (VORTEX Moment-Matched Noise & Noise-Order Holonomy — `P12` CONFIRMED)**: Equal-covariance Noise A vs B separates SSM recall by **`+0.1715`** (`0.7570` vs `0.5855`), and permuting the **exact same 16-step noise multiset** across Early-Write (`0.5100`), Mid-Hold (`0.3195`), and Late-Readout (`0.2910`) shifts recall by **`0.2305`** (energy diff `2.84e-14`).

### Sprint 05 Pre-Registered Scorecard (`results/sprint05/prediction_scorecard.json` — `14` Scored)
- **Summary**: `CONFIRMED`: `8` (`P01..P05, P07, P12, P13`) | `CONFIRMED_WITH_UNEXPECTED_TWIST`: `1` (`P10`) | `PARTIALLY_CONFIRMED`: `3` (`P08, P09, P11`) | `PARTIALLY_FALSIFIED_MAJOR_DISCOVERY`: `1` (`P06`) | `FALSIFIED_INFORMATIVE`: `1` (`P14`).

### Anomaly Registry (`discovery/anomaly_registry.jsonl` — `19` Total; `6` New in Sprint 05)
- **Sprints 03–04 (`13`)**: `ANOM-S03-E1-01`, `ANOM-S03-E1-03`, `ANOM-S03-E2-01`, `ANOM-S03-E2-02`, `ANOM-S03-E3-01`, `ANOM-S03-E3-02`, `ANOM-S04-X1-01`, `ANOM-S04-X1-02`, `ANOM-S04-X2-01`, `ANOM-S04-X2-02`, `ANOM-S04-X3-01`, `ANOM-S04-X3-02`, `ANOM-S04-X2-03`
- **`ANOM-S05-Y1-01` (`EXPLAINED_BY_EXISTING_THEORY`)**: Causal Isolation of SR Super-Continuous Acceleration: Conditional 2nd-Moment Radial Drift + Dynamic Symmetry Breaking on Signed Gates
- **`ANOM-S05-Y1-02` (`METRIC_BLINDNESS_CONFIRMED`)**: Moment-Matched Accessibility Separation: Identical Mean & Covariance Noise Laws Produce 0.000 vs 0.858 Durable Capture
- **`ANOM-S05-Y2-01` (`UNEXPECTED_ANOMALY`)**: Falsification of Static Control-Rank Conjecture (P06) & Exact Interval Proof (P07): Time-Invariant 2-DOF Diagonal C3 Fails (0.00), While Dynamic State/History Scaling (C2 Grad-Norm & C5a Momentum = 1.00) Succeeds
- **`ANOM-S05-Y2-02` (`REPRODUCED_ANOMALY`)**: Spontaneous Depth-Driven Freeze in Pure BFloat16 (7-bit Mantissa) & Deep Natural MLPs (L=2 -> L=8 Collapse)
- **`ANOM-S05-Y3-01` (`RANKING_REVERSAL_CONFIRMED`)**: SpinQuant Upper-Clipping vs Lower-Freeze Orthogonal Rotation Crossover on Learned SSMs
- **`ANOM-S05-Y3-02` (`METRIC_BLINDNESS_CONFIRMED`)**: VORTEX Equal-Covariance Noise Separation & Exact-Multiset Noise-Order Holonomy
<!-- AUTO_STATUS_END -->

---

## 4. Next Steps (ToT Round 4 Blind Reconciliation — Official Gate `65/100 LOCKED`, Gemini Provisional `79/100 LOCKED`)
1. Receive & reconcile **ChatGPT ToT Round 4 Blind Response** against Gemini's pre-committed `79/100 LOCKED` record (`meta/independent_predictions/tot_round4_gemini_blind.md`), update official `discovery_to_review_gate.yaml`, and execute Sprint 06 (`S06-Z1..Z3`).
2. Execute fresh-chat `Arm A..D` anti-drift reruns (`meta/tot_benchmarks/r2_frozen_bundle/`).
