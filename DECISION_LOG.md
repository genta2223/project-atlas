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
