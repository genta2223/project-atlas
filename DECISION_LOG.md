# Project ATLAS — Decision Log (Append-Only)

> **Rule**: Do not rewrite historical entries. Append new decisions, ToT syntheses, falsifications, and GO/NO-GO gates chronologically.

---

## [DL-000] 2026-12-11 — Closure of Project JANUS
- **Context**: Project JANUS (`genta2223/project-janus`, covering JANUS-G and JANUS-I) completed final audit and packaging.
- **Decision**: Freeze `project-janus` permanently at `v1.0.0-preprint` (commit `e5ce53f`, 51/51 SHA-256 manifest PASS, Note publication ready). Never mutate `project-janus` for subsequent ensemble research; launch a clean sibling repository `genta2223/project-atlas`.

---

## [DL-001] 2026-12-11 — 6-Persona Independent ToT Synthesis (Gemini × ChatGPT)
- **Context**: Independent 6-persona Tree-of-Thoughts comparison conducted across Gemini and ChatGPT to unify post-JANUS research directions and eliminate gauge illusions before coding.
- **Consensus Proposition — Future Response Separation (FRS)**:
  - Even when current observables match $\mathcal{O}(z_1) = \mathcal{O}(z_2)$, finite-horizon ($T$) and finite-budget ($E$) future dynamical responses separate: $D_{T,E}(z_1, z_2) > 0$.
- **Key Pre-Sprint Falsifications & Design Refinements**:
  1. **PRISM (Track 1)**: Rejected naive 2-layer rescaling gauge transforms as a positive test of higher-order NTK dynamics because rescaling alters initial $K_0 = \|J_0\|_2^2$. Adopted the **triple-product model** $f(a,b,c)=abc$ at $(1,1,2)$ vs. $(\sqrt{x_*},\sqrt{x_*},2/x_*)$ with $x_*=(\sqrt{33}-1)/2$, which matches both $f_0=2$ and $K_0=9$ exactly while separating $\dot{K}_0$ via $\mathscr{P}_2(\theta): r \mapsto DK(\theta)[-J^\top r]$ and $\Gamma(\theta,r) = (r^\top \dot{K} r)/(r^\top r)$. Adopted bilinear $f(a,b)=ab$ at $(1,2)$ vs. $(2,1)$ as exact symmetry negative control.
  2. **VORTEX (Track 2)**: Rejected unconstrained non-normality metrics (e.g., raw departure from normality $\|AA^\top - A^\top A\|$) because similarity transforms $A'=SAS^{-1}$ inflate non-normality without altering input-output memory when $(B,C,Q)$ co-transform. Mandated explicit state/observation noise $(q, R)$, I/O normalization, a similarity-transform invariance negative control, and a $2\times 2$ switching non-normal preview connecting to Sprint 02 input-dependent SSMs $A(u_t)$ and finite-precision collapse.
  3. **HOLONOMY (Track 3)**: Enforced strict distinction between operator non-commutativity and irreversibility. Defined **Hidden Order Effect** via $C(AB-BA)z=0$ with $CP(AB-BA)z \neq 0$, plus homogeneous-coordinate affine update commutators $[\widetilde{U}_1, \widetilde{U}_2]$ vs. linear $[U_1, U_2]$ and three negative controls (commuting, zero-commutator-on-state, and unobservable subspace).
- **Engineering & Audit Guardrails**:
  - CPU-first, single-GPU auxiliary only when necessary; `float64` + `SymPy` exact proof; mandatory positive + negative controls; unified JSON schema; SHA-256 manifest audit; `AST assert == 0` in runtime scripts; GitHub as Single Source of Truth with `SYNC_CONTEXT.md` (≤ 200 lines) for cross-AI copy-paste synchronization.

---

## [DL-002] 2026-12-12 — Sprint 01 Exact Baseline Execution & Ensemble GO Gate
- **Context**: Executed all three CPU-only Sprint 01 exact verification baselines (`PRISM`, `VORTEX`, `HOLONOMY`), validated AST zero-assert compliance (`0` asserts across `7` Python files), and audited SHA-256 asset integrity (`17/17` PASS).
- **Key Empirical & Algebraic Findings**:
  1. **PRISM (`PASS` / `GO`)**:
     - SymPy proved exact first-order equivalence on $f(a,b,c)=abc$ between $A=(1,1,2)$ and $B=(\sqrt{x_*},\sqrt{x_*},2/x_*)$ ($x_*=(\sqrt{33}-1)/2$): $f_A=f_B=2$, $K_A=K_B=9$, $\dot{r}_A=\dot{r}_B=-18$.
     - Higher-order kernel velocity separated strictly: $\dot{K}_A = \Gamma_A = -96.0$ vs. $\dot{K}_B = \Gamma_B \approx -87.2853$ ($\Delta \dot{K}_0 \approx -8.7147$), yielding $\ddot{r}_A = 354 \neq \ddot{r}_B \approx 336.5706$.
     - High-precision ODE integration (`DOP853`, `rtol=1e-12, atol=1e-14`) on $t \in [0,1]$ produced $\max_t |r_A(t)-r_B(t)| = 0.170107$ at $t=0.8975$, $L_2$ distance $0.133112$, and threshold crossing shift $t_B(r=0.5) - t_A(r=0.5) = -0.087112\text{ s}$. Bilinear negative control $(1,2)$ vs. $(2,1)$ yielded `0.00e+00` trajectory discrepancy.
  2. **VORTEX (`PASS` / `GO`)**:
     - Across `216` discrete Lyapunov configurations ($L=100$), non-normal Jordan shear $s>0$ lifted total memory capacity from the rank-1 normal ceiling toward rank-2 ($r=0.95, q=10^{-3}, R=10^{-3}, C=I_2$: $M_L(s=0)=0.9989 \to M_L(s=1)=1.9940$, $M_{\mathrm{tail}\ge 20}: 0.1422 \to 0.8216$) at the cost of quadratic state-noise amplification ($N_{\mathrm{state}}: 20.51 \to 2073.14$), tracing `9` non-dominated Pareto points.
     - Similarity-transform negative control inflated $\|AA^\top - A^\top A\|_F$ by **`10000.00x`** while preserving every lag memory $m_\ell$ within `1.11e-16`. Readout $C=(0,1)$ under $B=(0,1)^\top$ showed exact `0.0` sensitivity to shear $s$, whereas output-variance-normalized $C$ preserved non-trivial tail-memory reshaping.
     - $2\times 2$ switching preview ($r=0.75, s=2.0$) confirmed $\rho(A_0)=\rho(A_1)=0.75 < 1$ individually, yet alternating product reached effective per-step spectral radius **`2.25 > 1`** ($\sigma_{\max}(20) = 1.106\times 10^7$).
  3. **HOLONOMY (`PASS` / `GO`)**:
     - Exact $\mathbb{Q}$-rational SymPy proof on invertible operators ($\det A = \det B = 1/4 \neq 0$) established $C(AB-BA)z = 0$ and $CB(AB-BA)z = 1/8 = 0.125$, separating non-Abelian holonomy from irreversibility.
     - Homogeneous $3\times 3$ affine SGD operators $[\widetilde{U}_1, \widetilde{U}_2]$ demonstrated both pure translation holonomy ($[U_1,U_2]=0, \mu_1\neq\mu_2$: `0` now $\to$ `+1/2` future) and coupled Hessian-center holonomy ($[U_1,U_2]\neq 0, \mu_1\neq\mu_2$: `0` now $\to$ `+1/32` future). All `3/3` negative controls passed, including $\Delta z = [1/2, 0]^\top \neq 0$ trapped inside $\ker\mathcal{O}(C,A)$ ($CA^k\Delta z = 0$ verified analytically and for $k=0\dots 25$).
- **Decision**: **ENSEMBLE GO** for Sprint 02 across all three tracks.

---

## [DL-003] 2026-12-12 — Sprint 02 (3 Cross-Track Scripts + 1 FRG Litmus + 6-Persona ToT Meta-Log) & STRONG GO
- **Context**: Implemented and executed the joint Gemini × ChatGPT Sprint 02 specification moving from quantitative small separations to **qualitative escape/stagnation transitions**, **cross-track confluence (`PRISM×HOLONOMY`, `PRISM×VORTEX`, `VORTEX×HOLONOMY`)**, **held-out Future Response Hierarchy (`L0`–`L3`) litmus validation**, and **6-Persona ToT Assistant defect-capture logging** (`meta/tot_ablation_log.md`).
- **Gate Results (`4/4 PASS` — Ensemble Decision: `STRONG GO`)**:
  1. **Gate A — PRISM-QG Qualitative & Quantized Phase Transition (`PASS`)**:
     - SymPy proved exact 0th/1st-order equivalence on $f(a,b)=(a,a^2 b^2)^\top, y=(1,1)^\top$ between $\theta_R=(0,1)$ and $\theta_E=(0,0)$ ($f_0=(0,0)^\top, J_0=K_0=\mathrm{diag}(1,0), r_0=(-1,-1)^\top, \dot{r}_0=(1,0)^\top$) with qualitative separation $\Gamma_R(0)=2 > 0$ ($\ddot{r}_R=(1,2)^\top$, trapping box $\mathcal{D}=[1/2,2]\times[1/4,2]$ verified positively invariant, `DOP853` $L_R(40)=2.90\times 10^{-18} \to 0$) vs. closed-form $L_E(t)=\frac{1}{2}e^{-2t}+\frac{1}{2} \to 0.5$.
     - Logarithmic escape law verified across $\varepsilon \in [10^{-12}, 10^{-3}]$: $T_{\mathrm{escape}} \approx 0.5017\ln(1/\varepsilon) + c = 0.2509\ln(1/\Gamma_0) + c$ ($R^2 = 0.999990$).
     - Multi-output gate $(0,1,0)$ selectively repaired Channel 2 (`err=1.18e-15`) while Channel 3 stayed frozen (`err=1.0`).
     - Quantized GD $\theta_{k+1} = Q_\Delta(\theta_k - \eta\nabla L)$ (`27` trials, $\eta\in\{0.05,0.1,0.2\}, \Delta=10^{-3}$) confirmed `100%` permanent freezing of non-zero grid weights inside $|b_0| < \Delta/(4\eta a_{\max}^2)$ (`FINITE_PRECISION` phase transition).
  2. **Gate B — PRISM × HOLONOMY Continual Order Curvature (`PASS`)**:
     - Across `5` discovery + `12` held-out confirmation seeds (`float64` 2-layer `tanh` MLP on 16-point $\{-1,1\}^4$ hypercube), 100-step `Common` consolidation cut recency common-loss gap $\Delta_L$ by `10x` (`4.84e-3 -> 4.86e-4`), isolating true path holonomy $|\Delta\Gamma| = 0.2966$ which predicts PH-1 nonlinear repair gain beyond fixed-NTK (Spearman $\rho = 0.7034$) and PH-2 natural target separation.
     - Infinitesimal commutator $\Phi_B^\tau\Phi_A^\tau - \Phi_A^\tau\Phi_B^\tau$ matched $\tau^2[g_A,g_B]$ (max rel error `1.59e-3`) and predicted $\Delta\Gamma$ with **Pearson $r = 0.999998$** (Spearman $\rho = 0.9975$).
  3. **Gate C — VORTEX × HOLONOMY Switching JSR & Finite Precision (`PASS`)**:
     - SymPy proved exact JSR $\rho_{\mathrm{JSR}} = (\sqrt{s^2+4r^2}+s)/2$ and critical threshold $s_c = 1 - r^2$.
     - Identical input histograms ($T=64$, 32 zeros / 32 ones) at $r=0.75, \delta=+0.2$ separated by **`4.10e+08x`** in operator norm between block `S1` (`7.49e-6`) and alternating `S2` (`3.07e+3`).
     - Across `810` multi-precision trials (`float64/32/16`, `fixed16/8/4` at $H=16$), deterministic **DQE** upper-bounded `100%` of non-saturated quantization errors (median $E_{\mathrm{obs}}/\mathrm{DQE} = 0.060$) while **Noise Response Gramian** $\sigma_{\mathrm{NRG}}$ captured typical scale (median $E_{\mathrm{obs}}/\sigma_{\mathrm{NRG}} = 0.810$). Hidden Order $C(h_{AB}-h_{BA})=0$ mapped cleanly into `MANIFESTED`, `BURIED_BY_QUANTIZATION`, and `OVERFLOW_COLLAPSE`.
  4. **Gate D — Integrated FRG Litmus & Counterexample (`PASS` / `STRONG GO`)**:
     - On `69` held-out Confirmation items (`35` Discovery items, covering all 6 `failure_type`s), predictive performance rose strictly across the hierarchy: Spearman $\rho$ **`0.030 (L0) -> 0.262 (L1) -> 0.417 (L2) -> 0.907 (L3)`**; Balanced Accuracy **`0.551 (L0) -> 0.567 (L1) -> 0.709 (L2) -> 0.924 (L3)`**.
     - Explicit fixed-LTI counterexample confirmed Control-side FRG has exact `0.0` sensitivity to initial-state holonomy, whereas State-side Observability Gramian $\sqrt{\Delta z^\top \mathcal{O}_T \Delta z}$ predicts future output separation (`0.2132` vs `0.0`) to machine precision (`0.0` error).
- **Audit & Meta-Log**: `meta/tot_ablation_log.md` committed (`6/6` Turn-3 Assistant defect captures documented + 4-arm ablation schema); `AST assert == 0` across all `11` `.py` files; `33/33` SHA-256 manifest PASS.

---

## [DL-004] 2026-12-12 — Transition to Pure Discovery Phase (`Gate 49/100 LOCKED`) & Sprint 03 (E1/E2/E3) Anomalies
- **Context**: Froze all paper/preprint authoring (`discovery/discovery_to_review_gate.yaml`: `49/100 LOCKED`, requiring $\ge 85/100$, $\ge 15/20$ per axis, `0` fatal disqualifiers, and `2` consecutive independent-evidence passes). Pre-registered `5` hypotheses in `discovery/prediction_registry.jsonl` and executed Sprint 03 E1, E2, E3 to actively **break with history, diagnose with noise, and break our own metrics ($\Gamma_0$ / FRG)**, recording `6` empirical anomalies/breakdowns in `discovery/anomaly_registry.jsonl`.
- **Major Pure-Discovery Findings & Self-Falsifications**:
  1. **E1 — $\ell_2$-vs-$\ell_\infty$ Precision-Induced History Ranking Reversal (`ANOM-S03-E1-01`, `ANOM-S03-E1-03`)**:
     - Affine single-gate history ($b_0=0.004, \eta_h=0.5, \alpha=-0.016, \beta=0.020$) produced exact $b_{AB}=+0.007$ vs $b_{BA}=-0.002$ with identical $f_0, J_0, K_0, r_0, \dot{r}_0$; fixed-point $\Delta=10^{-3}$ yielded `AB_ONLY_SUCCESS` while `float16` local ULP rescued both.
     - In 2-channel gate $f=(a, a^2(b_1^2+b_2^2))^\top$, distributed $AB=(0,0.004,0.004)$ ($\Gamma_{AB}=6.4\times 10^{-5}, \|b\|_\infty=0.004$) beat concentrated $BA=(0,0.0055,0)$ ($\Gamma_{BA}=6.05\times 10^{-5}, \|b\|_\infty=0.0055$) in `float64` (ODE `4.7266s < 4.7424s`, GD step `96 < 97`), yet **completely reversed under quantization ($\Delta=10^{-3}, \eta=0.05$)** where AB froze permanently ($L=0.5$) and BA converged (step `118`, $L=1.92\times 10^{-4}$) across **`4/4` lattice phases** (`20` reversal cells in 2D dispersion×$\Delta$ map). Falsifies $O(n)$-isotropic $\Gamma_0$ under coordinate quantization.
  2. **E2 — Stochastic Escape Warm-Up Lag, Operational Stagnation Diagnostics, & Quartic Blow-Up (`ANOM-S03-E2-01`, `ANOM-S03-E2-02`)**:
     - Across `200` Monte Carlo trials/condition, Stochastic Rounding rescued all $n_0 \in \{1..5\}$ (`100%` escape at $n_0=1$, heavy $1/n_0^2$ right tail Q95 `142.0` steps), while uncovering a systematic **`+13..+26` step positive lag** over static $a=1$ harmonic theory ($n_0=5$: `14.85` vs `2.00`; $n_0=1$: `48.36` vs `22.83`) due to quadratic jump suppression $p_k \propto a_k^2$ during upstream feature warm-up.
     - 6-mode trace-matched diagnostic matrix separated structural saddle $b_0=0$ (`SR=0.00`, `a-noise=0.00`, `grad-noise=0.00`, `b-noise=1.00`) from quantized trap $b_0=0.002$ (`SR=1.00`, `grad-noise=0.96`).
     - Sub-grid directional noise ($\sigma=0.12\Delta$) inverted optimal rescue direction by history ($H_1$: $b_1$-noise `1.000` vs $b_2$-noise `0.025`; $H_2$: $b_2$-noise `1.000` vs $b_1$-noise `0.020`), while unannealed multiplicative gradient noise suffered `90%` post-escape quartic blow-up once $b \sim O(1)$.
  3. **E3 — Complete $\Gamma_0$ Blindness for Response Depth $d_{\mathrm{resp}} = m \ge 3$ & Post-Convergence Stiffness Rebound (`ANOM-S03-E3-01`, `ANOM-S03-E3-02`)**:
     - SymPy proved $\dot{K}_R(0)=0$ and $\Gamma_R(0)=0=\Gamma_E(0)$ for **`5/6` depths ($m \in \{3,4,5,8,16\}$)** ($\frac{d^m}{dt^m}\Delta f_2|_{t=0} = m!$), reducing $\Gamma_0$ recall on escaping runs to **`11.8%`**, whereas finite-step rollout probes achieved `35.3%` ($k=5$), `70.6%` ($k=20$), and `94.1%` ($k=100$).
     - Uncovered two unexpected phenomena at $m=16$: (i) naive Taylor visibility $\Delta^{1/16} = 0.750\text{ s}$ fails against true kinematic visibility $-\ln(1-\Delta^{1/16}) \approx 1.300\text{ s} \sim \ln m$; (ii) discrete GD ($\eta=0.02$, even at fine $\Delta=10^{-6}$) reaches $L \le 10^{-2}$ at step `75` and **violently rebounds to $L \approx 0.31..0.52$ across `7/9` runs** because target Hessian stiffness $\lambda_{\max}(H(1,1)) \approx m^2+5 = 261 > 2/\eta = 100$ violates discrete stability right after escaping flat origin invisibility!
- **Gate Status**: Remains **`LOCKED` (`Pure Discovery Phase`)**; no paper files generated.

---

## [DL-005] 2026-12-12 — 6-Persona ToT Round 2 (Anti-Consensus) Gemini Blind Pre-Commitment
- **Context**: Ahead of receiving ChatGPT's independent Round 2 evaluation on Sprint 03 (`d552cb0`), locked Gemini's 4-turn 6-Persona ToT (Einstein, Dirac, von Neumann + Assistant A [Math], Assistant B [Precision/Confounders], Assistant C [Anti-Consensus Explorer]) into GitHub SSOT with SHA-256 manifest verification to guarantee zero post-hoc editing.
- **Key Pre-Committed Artifacts**:
  - Narrative 4-turn blind log: `meta/independent_predictions/tot_round2_gemini_blind.md`
  - Machine-readable ablation record: `meta/exploration_ablation.jsonl` (`round_id: "TOT-R2-S03"`, `blind_status: "COMMITTED_BEFORE_CHATGPT_RESPONSE"`)
  - Blind comparison table initialized (`ChatGPT: PENDING (Blind)`): `meta/tot_ablation_log.md`
- **Key Substantive Highlights Locked**:
  1. **Analytical Fixed-$\eta$ Emptiness Condition (Assistant A)**: $\frac{\Delta(m^2+5)}{8|b|} \ge 1 \implies$ empty globally convergent fixed-$\eta$ window (mandating Adam / LR-scheduler controls in Sprint 04).
  2. **Scale-Confounder Guardrail (Assistant B)**: Natural MLP $\ell_2$-vs-$\ell_\infty$ experiments must control total $\ell_2$ weight norm and run both uniform INT8/fixed-point $\Delta$ and logarithmic FP16/BF16 ULP.
  3. **Anti-Consensus Catch (Assistant C)**: Extracted the **Rescue-then-Destruction Paradox** from `ANOM-S03-E2-02` (`gradient_noise` rescues `96%` of quantized freezes then suffers `90%` quartic blow-up at target curvature) and enforced strict Generality bottleneck scoring (`Axis 2: 6/20`, provisional Gemini total **`56/100 LOCKED`**).
  4. **Proposed Sprint 04 Tracks**: `E4-1` (norm-matched natural MLP $\ell_2$ vs $\ell_\infty$), `E4-2` (deep MLP Impossible $\eta$ Window + SGD Rescue-Destruction + Active Probe), `E4-3` (learned small RNN/SSM $2\times 2$ Train $\times$ Eval precision).
- **Governance Invariant**: Official `discovery/discovery_to_review_gate.yaml` remains at `49/100 LOCKED` until ChatGPT's blind response is received and reconciled.
