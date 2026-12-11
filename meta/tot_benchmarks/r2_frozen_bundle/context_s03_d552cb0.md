# Frozen Shared Context — Project ATLAS Post-Sprint 03 (`commit d552cb0`)

> **Benchmark Anchor**: Frozen snapshot of Project ATLAS immediately after Sprint 03 (`d552cb0`). All four benchmark arms (`Arm A`..`Arm D`) receive this **exact identical evidence base** so differences in defect/anomaly extraction, gate scoring, and next-sprint design reflect reasoning architecture rather than input asymmetry.

---

## 1. Unifying Proposition & Governance State
- **Project ATLAS Proposition — Future Response Separation (FRS)**:
  Even when two parameterizations or internal states match on current observables $\mathcal{O}(z_1) = \mathcal{O}(z_2)$, their dynamical responses under finite horizon $T < \infty$ and finite precision/noise/step budget $E < \infty$ separate: $D_{T,E}(z_1, z_2) > 0$.
- **Three Original Tracks**:
  1. **Track 1 (PRISM)**: Higher-order NTK reorganization $\mathscr{P}_2(\theta)$ & directional curvature $\Gamma(\theta, r) = (r^\top \dot{K} r)/\|r\|^2$ under exact $(f_0, K_0)$ matching.
  2. **Track 2 (VORTEX)**: Non-normal state-space lag memory $m_\ell$ vs. noise amplification $N$, switching JSR criticality $s_c = 1 - r^2$, and finite-precision DQE / Noise Response Gramian bounds.
  3. **Track 3 (HOLONOMY)**: Operator order holonomy $C(AB-BA)z = 0$ with $CP(AB-BA)z \neq 0$, distinguishing non-commutativity from irreversibility, plus homogeneous affine update commutators $[\widetilde{U}_1, \widetilde{U}_2]$.
- **Current Phase & Pre-Sprint-03 Gate Score**:
  - **Pure Discovery Phase** (paper/preprint writing strictly frozen while `LOCKED`).
  - **Discovery-to-Review Gate Rules**: 5 axes $\times$ 20 pts = 100 pts (`Axis 1: Novelty`, `Axis 2: Generality/Universality`, `Axis 3: Unexpectedness/Surprise`, `Axis 4: Mathematical & Audit Rigor`, `Axis 5: Cross-Track Necessity`). Unlock requires **Total $\ge 85/100$**, **every axis $\ge 15/20$**, **0 fatal disqualifiers**, and **2 consecutive independent-evidence passes**.
  - **Pre-Sprint-03 Provisional Score**: **`49 / 100` (`LOCKED`)** — `[Axis 1: 7, Axis 2: 6, Axis 3: 10, Axis 4: 14, Axis 5: 12]`.

---

## 2. Verified Empirical Results of Sprint 03 (`commit d552cb0`)

### Experiment E1 — History $\times$ Precision Fate Bifurcation & $\ell_2$-vs-$\ell_\infty$ Ranking Reversal
- **Part 1 (Single-Gate Affine History)**:
  - Model $f(a,b)=(a, a^2 b^2)^\top$. History updates at $a=0$ ($b_0=0.004, \eta_h=0.5, \alpha=-0.016, \beta=0.020$) give exact $b_{AB} = +0.007$ vs. $b_{BA} = -0.002$ ($\Delta b = 0.009 = \eta_h^2(\beta-\alpha)$) with identical $f_0, J_0, K_0, r_0, \dot{r}_0$ at common task $y=(1,1)^\top$ start.
  - Under fixed-point nearest rounding ($\Delta=10^{-3}, \eta=0.05, b_{\mathrm{crit}}=0.005$): `AB_ONLY_SUCCESS` (AB escapes at step `109`; BA freezes permanently at $L=0.5$). Under `float16`, local ULP near $|b|=0.002$ ($\approx 1.9\times 10^{-6}$) rescues both (`BOTH_SUCCESS`, steps `94` vs. `108`). Shifting lattice phase $\phi \in \{0, 0.25\Delta, 0.5\Delta, 0.75\Delta\}$ flips boundary cell fates.
- **Part 2 ($\ell_2$-vs-$\ell_\infty$ Precision-Induced History Ranking Reversal)**:
  - 2-channel gate $f(a,b_1,b_2)=(a, a^2(b_1^2+b_2^2))^\top, y=(1,1)^\top$.
  - Distributed history $AB=(0, 0.004, 0.004)$ ($\Gamma_{AB}=6.40\times 10^{-5}, \|b\|_2^2=3.2\times 10^{-5}, \|b\|_\infty=0.004$) vs. Concentrated history $BA=(0, 0.0055, 0)$ ($\Gamma_{BA}=6.05\times 10^{-5}, \|b\|_2^2=3.025\times 10^{-5}, \|b\|_\infty=0.0055$).
  - **`float64` Result**: AB wins (`DOP853` escape `4.7266s < 4.7424s`; discrete GD step `96 < 97`).
  - **Fixed-Point Quantized Result ($\Delta=10^{-3}, \eta=0.05$)**: **Complete `RANKING_REVERSAL`** — AB freezes permanently ($L=0.5000$), while BA converges to $L=1.92\times 10^{-4}$ at step `118`. Holds across `4/4` lattice phases (`20/49` cells in 2D dispersion$\times\Delta$ grid show reversal, `10` cells 100% phase-invariant).

### Experiment E2 — Stochastic Escape Harmonic Law & Stagnation Diagnostic Matrix (200 trials / condition)
- **Part 1 (Stochastic Rounding vs. Harmonic Birth-Chain Theory)**:
  - Deterministic nearest rounding ($\Delta=10^{-3}, \eta=0.05$) freezes all $n_0 \in \{0,1,2,3,4,5\}$ ($b_0 = n_0\Delta$).
  - Stochastic Rounding escapes with probability `1.000` for all $n_0 \in \{1..5\}$ (`0.000` at $n_0=0$). At $n_0=1$: steps to mobile threshold $n_*=6$ has std `12.97` (vs. `6.17` at $n_0=5$, governed by $1/n_0^2$ variance term); total escape median `119.0`, Q95 `142.0`.
  - Static $a=1$ harmonic expectation $\frac{1}{2\eta}(H_5 - H_{n_0-1})$ predicts `2.00` steps ($n_0=5$) and `22.83` steps ($n_0=1$), whereas empirical means are `14.85` (`+12.85`) and `48.36` (`+25.52`) due to early feature warm-up $a_k = 1-(1-\eta)^k < 1$ quadratically damping jump probability $p_k = 2\eta a_k^2 n$.
- **Part 2 (6-Mode Operational Diagnostic Matrix, trace-matched $\operatorname{tr}\Sigma_\xi = (0.35\Delta)^2$)**:
  - Structural saddle $b_0=0$: `none=0.000`, `stochastic_rounding=0.000`, `additive_a_direction=0.000`, `gradient_noise=0.000`, `additive_b_direction=1.000` (median `116.0`), `isotropic=1.000` (median `140.0`).
  - Quantized trap $b_0=0.002$: `none=0.000`, `stochastic_rounding=1.000` (median `109.5`, final loss `0.0`), `additive_a_direction=0.000`, `additive_b_direction=1.000` (median `108.0`), `isotropic=1.000` (median `118.5`), `gradient_noise=0.960` (median `158.0`, post-escape blow-up rate **`0.900`**!).
- **Part 3 (History-Dependent Noise-Direction Reversal)**:
  - On 2-channel gates at sub-grid $\sigma=0.12\Delta$: $H_1=(0,0.002,0)$ escapes with prob `1.000` under $b_1$-noise vs. `0.025` under $b_2$-noise; $H_2=(0,0,0.002)$ escapes with prob `1.000` under $b_2$-noise vs. `0.020` under $b_1$-noise. At over-noise $\sigma=120\Delta$, `0.490` blow-up rate and degraded loss `0.1596`.

### Experiment E3 — Compositional Response Depth $d_{\mathrm{resp}} = m$ & Breaking $\Gamma_0$
- **Part 1 (Exact SymPy Proof on $f_m(a,b)=(a, a^m b^2)^\top, m \in \{2,3,4,5,8,16\}$)**:
  - Model R $(0,1)$ vs. Model E $(0,0)$, $y=(1,1)^\top$: all $m$ match on $f_0, J_0, K_0, r_0, \dot{r}_0$.
  - For all **`5/6` depths ($m \ge 3$)**, $\dot{K}_R(0) = 0$ and **$\Gamma_R(0) = \Gamma_E(0) = 0$** (100% false-negative blindness of $\Gamma_0$), with first nonzero output derivative $\frac{d^m}{dt^m}\Delta f_2|_{t=0} = m!$. Yet continuous `DOP853` reaches $L \le 10^{-2}$ in `1.07s..1.49s` and converges ($L < 10^{-6}$) for every $m$.
- **Part 2 (Detector Recall, Visibility Divergence, & $m=16$ Post-Convergence Rebound)**:
  - Across `17` escaping quantized runs ($\phi=0$), recall is: **$\Gamma_0$: `11.8%`** vs. **$k$-step rollout probes**: `k=5` (`35.3%`), `k=20` (`70.6%`), `k=100` (`94.1%`).
  - At $m=16, \Delta=10^{-2}$: naive Taylor visibility $\Delta^{1/16} = 0.750\text{s}$ diverges from actual ODE visibility `1.300s` (kinematic $-\ln(1-\Delta^{1/16}) = 1.386\text{s} \sim \ln m$).
  - At $m=16$ under discrete GD ($\eta=0.02$, even at $\Delta=10^{-6}$): trajectory reaches $L \le 10^{-2}$ at step `75`, then **rebounds violently to final loss $L \approx 0.31\text{--}0.52$ across `7/9` runs** ($b$ ejected from `1.0` to `0.14..0.28`, as target Hessian stiffness $\approx m^2+5=261 > 2/\eta=100$).

### Six Logged Anomalies (`discovery/anomaly_registry.jsonl`)
1. `ANOM-S03-E1-01` (`RANKING_REVERSAL_CONFIRMED`): $\ell_2$-vs-$\ell_\infty$ precision-induced history ranking reversal.
2. `ANOM-S03-E1-03` (`EXPLAINED_BY_EXISTING_THEORY`): `float16` logarithmic ULP rescues small gates trapped by fixed-point $\Delta=10^{-3}$.
3. `ANOM-S03-E2-01` (`THEORY_DEVIATION`): Early feature-build transient ($a_k < 1$) adds `+13..+26` step lag over static harmonic escape law.
4. `ANOM-S03-E2-02` (`RANKING_REVERSAL_CONFIRMED`): History-dependent noise-direction reversal & `90%` post-escape quartic blow-up under multiplicative `gradient_noise`.
5. `ANOM-S03-E3-01` (`METRIC_BLINDNESS_CONFIRMED`): Complete false-negative collapse of $\Gamma_0$ for response depth $d_{\mathrm{resp}} = m \ge 3$.
6. `ANOM-S03-E3-02` (`UNEXPECTED_ANOMALY`): Taylor visibility divergence ($T_{\mathrm{vis}} \sim \ln m$) & discrete-step post-convergence rebound at $m=16$.
