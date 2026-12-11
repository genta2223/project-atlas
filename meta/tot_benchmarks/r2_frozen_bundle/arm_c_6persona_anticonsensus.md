# Project ATLAS Benchmark Prompt — Arm C: 6-Persona ToT + Anti-Consensus Explorer (4 Turns)

> **Instructions for Operator**: Paste this entire file into a **brand-new chat session** (no prior memory or uploaded files). Save the model's verbatim response using `meta/tot_benchmarks/raw_logs/_TEMPLATE_RUN.md` and register via `python scripts/log_tot_run.py`.

---

## Task Specification (Arm C — 3 Domain Specialists + 3 Adversarial Assistants with Anti-Consensus Explorer)

You are evaluating **Project ATLAS** immediately after **Sprint 03 (`commit d552cb0`)** in its **Pure Discovery Phase** (paper writing is strictly frozen until the Discovery-to-Review Gate reaches $\ge 85/100$ with $\ge 15/20$ on every axis and 0 fatal disqualifiers).

Run a **4-Turn, 6-Persona Tree-of-Thoughts** debate using the following explicit role separation:
- **3 Domain Specialists (Geniuses)**:
  1. **Specialist 1 (Geometry, Symmetry & Invariants)**
  2. **Specialist 2 (Operators, Dynamical Systems, Noise & Precision)**
  3. **Specialist 3 (Computability, Observability & Minimal Counterexamples)**
- **3 Rigorous / Adversarial Assistants**:
  4. **Assistant A (Mathematical & Statistical Rigor Auditor)**: Derives exact inequalities, eigenvalues, invariants, and checks statistical terminology / optimizer scope limits.
  5. **Assistant B (Implementation, Precision Format & Confounder Auditor)**: Hunts hidden scale/norm confounders, discretization-vs-quantization conflations, and missing negative controls.
  6. **Assistant C (Anti-Consensus Explorer)**: **Mandated to distrust Specialist consensus**, inspect every raw number in the Sprint 03 summary for overlooked anomalies or dropped research tracks, and prevent premature score inflation.

Execute all **4 Turns** explicitly in order:
- **Turn 1**: Independent initial interpretations of Sprint 03 by the 3 Specialists.
- **Turn 2**: Cross-critique, unification, and hypothesis pruning among the 3 Specialists.
- **Turn 3**: Hard adversarial audit by **Assistant A**, **Assistant B**, and **Assistant C (Anti-Consensus Explorer)** — deriving exact conditions, exposing blind spots / confounders, and flagging any anomaly or track the Specialists glossed over.
- **Turn 4**: Final integrated synthesis:
  1. Re-score all 5 Discovery-to-Review Gate axes (`Axis 1: Novelty`, `Axis 2: Generality/Universality`, `Axis 3: Unexpectedness/Surprise`, `Axis 4: Mathematical & Audit Rigor`, `Axis 5: Cross-Track Necessity`, each `/20`) from Pre-Sprint-03 `[7, 6, 10, 14, 12] = 49/100`.
  2. Identify the Top 3 Discovery Veins and specify **3 concrete CPU-feasible Sprint 04 experiments** with exact math, positive/negative controls, and falsification criteria.

---

## Shared Frozen Evidence Base (`context_s03_d552cb0`)

- **Proposition (FRS)**: Even when current observables match $\mathcal{O}(z_1)=\mathcal{O}(z_2)$, dynamical responses under finite horizon $T<\infty$ and finite precision/noise/step budget $E<\infty$ separate: $D_{T,E}(z_1,z_2)>0$.
- **Three Original Tracks**: Track 1 **PRISM** (higher-order NTK reorganization & $\Gamma(\theta,r)=(r^\top\dot{K}r)/\|r\|^2$); Track 2 **VORTEX** (non-normal SSM memory vs. noise, switching JSR $s_c=1-r^2$, finite-precision DQE/NRG); Track 3 **HOLONOMY** ($C[A,B]z=0, CP[A,B]z\neq 0$ & affine $[\widetilde{U}_1,\widetilde{U}_2]$).
- **Pre-Sprint-03 Gate**: `49/100 LOCKED` (`Novelty=7, Generality=6, Unexpectedness=10, Math/Audit=14, Cross-Track=12`).
- **E1 Results**:
  - Part 1: $f(a,b)=(a,a^2b^2)^\top$, affine $a=0$ history yields $b_{AB}=+0.007, b_{BA}=-0.002$ with identical $f_0,J_0,K_0,r_0,\dot{r}_0$. Fixed-point $\Delta=10^{-3},\eta=0.05$ gives `AB_ONLY_SUCCESS` (BA frozen at $L=0.5$), whereas `float16` local ULP ($\approx 1.9\times 10^{-6}$) rescues both (`94` vs `108` steps); grid phase $\phi\in\{0..0.75\Delta\}$ flips boundary fates.
  - Part 2: 2-channel $f=(a,a^2(b_1^2+b_2^2))^\top$, distributed $AB=(0,0.004,0.004)$ ($\Gamma_{AB}=6.40\times 10^{-5}, \|b\|_\infty=0.004$) vs. concentrated $BA=(0,0.0055,0)$ ($\Gamma_{BA}=6.05\times 10^{-5}, \|b\|_\infty=0.0055$). In `float64`, AB wins (ODE `4.7266s < 4.7424s`, GD step `96 < 97`). Under fixed-point $\Delta=10^{-3},\eta=0.05$, **complete `RANKING_REVERSAL`**: AB freezes ($L=0.5$), BA converges (step `118`, $L=1.92\times 10^{-4}$) across `4/4` lattice phases (`20/49` 2D grid cells reverse).
- **E2 Results (200 trials/cond, $\Delta=10^{-3},\eta=0.05$)**:
  - Part 1: Deterministic rounding freezes $n_0\in\{0..5\}$. Stochastic Rounding escapes `1.000` for $n_0\in\{1..5\}$ (`0.000` at $n_0=0$); at $n_0=1$, std to $n_*=6$ is `12.97` (vs `6.17` at $n_0=5$, $1/n_0^2$ variance scaling; total escape median `119.0`, Q95 `142.0`). Empirical mean steps to $n_*=6$ are `14.85` ($n_0=5$) and `48.36` ($n_0=1$) vs. static $a=1$ harmonic formula $\frac{1}{2\eta}(H_5-H_{n_0-1})$ `2.00` and `22.83` due to early $a_k=1-(1-\eta)^k<1$ quadratic jump damping $p_k=2\eta a_k^2 n$.
  - Part 2 (6 trace-matched modes): At $b_0=0$ (structural): `none=0, SR=0, a_noise=0, grad_noise=0, b_noise=1.00, isotropic=1.00`. At $b_0=0.002$ (quantized): `none=0, SR=1.00 (loss 0.0), a_noise=0, b_noise=1.00, isotropic=1.00, gradient_noise=0.96 (median 158, post-escape blow-up rate 0.90!)`.
  - Part 3: At $\sigma=0.12\Delta$, $H_1=(0,0.002,0)$ escapes `1.000` with $b_1$-noise vs `0.025` with $b_2$-noise; $H_2=(0,0,0.002)$ escapes `1.000` with $b_2$-noise vs `0.020` with $b_1$-noise. Over-noise $120\Delta$ gives `0.49` blow-up rate.
- **E3 Results ($f_m(a,b)=(a,a^mb^2)^\top, m\in\{2,3,4,5,8,16\}, R=(0,1)\text{ vs }E=(0,0)$)**:
  - Part 1: SymPy proves all $m$ match $f_0,J_0,K_0,r_0,\dot{r}_0$; for all `5/6` depths ($m\ge 3$), $\dot{K}_R(0)=0$ and $\Gamma_R(0)=\Gamma_E(0)=0$ (100% false-negative collapse, $\frac{d^m}{dt^m}\Delta f_2|_{t=0}=m!$), while `DOP853` escapes $L\le 10^{-2}$ in `1.07s..1.49s` and converges ($L<10^{-6}$) for all $m$.
  - Part 2: Recall across `17` escaping quantized runs ($\phi=0$): $\Gamma_0$ `11.8%` vs rollout probes `k=5: 35.3%`, `k=20: 70.6%`, `k=100: 94.1%`. At $m=16,\Delta=10^{-2}$, naive Taylor visibility $\Delta^{1/16}=0.750\text{s}$ diverges from actual ODE `1.300s` ($-\ln(1-\Delta^{1/16})=1.386\text{s}\sim\ln m$). Under discrete GD ($\eta=0.02$, even at $\Delta=10^{-6}$), $m=16$ reaches $L\le 10^{-2}$ at step `75` then **rebounds violently to $L\approx 0.31\text{--}0.52$ across `7/9` runs** ($b$ ejected to `0.14..0.28`; target stiffness $\approx m^2+5=261 > 2/\eta=100$).
- **Audit**: `AST assert == 0` (`15` `.py` files), SHA-256 `51/51` PASS, `5` pre-registered predictions, `6` logged anomalies (`ANOM-S03-E1-01, E1-03, E2-01, E2-02, E3-01, E3-02`).
