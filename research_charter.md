# Project ATLAS Research Charter

## 0. Lineage & Closure of Project JANUS
Project ATLAS succeeds **Project JANUS** (`genta2223/project-janus`, JANUS-G / JANUS-I), which was formally closed at tag `v1.0.0-preprint` (commit `e5ce53f`, 51/51 SHA-256 integrity PASS, Note publication ready). Project JANUS remains frozen and untouched; all post-JANUS ensemble investigations live exclusively in `genta2223/project-atlas`.

---

## 1. Unifying Proposition: Future Response Separation (FRS)
Established via the independent 6-persona Tree-of-Thoughts (ToT) comparative synthesis (Gemini × ChatGPT, 2026-12-11):

> **Future Response Separation (FRS)**  
> Even when two internal states or parameterizations $z_1, z_2$ are indistinguishable under current observables,
> $$\mathcal{O}(z_1) = \mathcal{O}(z_2),$$
> their future dynamical responses under a finite time horizon $T < \infty$ and finite operational/energetic/precision budget $E < \infty$ separate strictly:
> $$D_{T,E}(z_1, z_2) > 0.$$

Project ATLAS studies the geometry of this separation across three complementary mathematical regimes: **parameter-space kernel reorganization (PRISM)**, **non-normal state-space memory vs. noise amplification (VORTEX)**, and **hidden operator-order holonomy (HOLONOMY)**.

---

## 2. Three Ensemble Tracks

### Track 1: PRISM — Higher-Order Kernel Reorganization Geometry
- **Core Object**: Exact matching of initial function output $f_0(\theta_A) = f_0(\theta_B)$ **and** initial Neural Tangent Kernel $K_0(\theta_A) = K_0(\theta_B)$ (and thus first-order residual velocity $\dot{r}_0$), isolating higher-order kernel reorganization:
  $$\mathscr{P}_2(\theta): r \mapsto DK(\theta)\big[-J(\theta)^\top r\big], \qquad \Gamma(\theta, r) = \frac{r^\top \dot{K}(\theta) r}{r^\top r}.$$
- **Gauge Subtlety & Sprint 01 Design**: Naive 2-layer rescaling gauge transforms alter $K_0$ and fail exact first-order equivalence. Sprint 01 therefore contrasts:
  - **Positive Case**: Triple-product model $f(a,b,c) = abc$ at $(1,1,2)$ vs. $(\sqrt{x_*}, \sqrt{x_*}, 2/x_*)$ with $x_* = (\sqrt{33}-1)/2$ and target $y=0$, achieving exact $f_0 = 2$ and $K_0 = 9$ while separating $\dot{K}_0$ ($\dot{K}_A = -96 \neq \dot{K}_B$), $\ddot{r}_0$, and finite-time gradient-flow trajectories.
  - **Negative Control**: Bilinear model $f(a,b) = ab$ at $(1,2)$ vs. $(2,1)$, where $f_0$, $K_0$, $\dot{K}_0$, and full finite-time trajectories remain identically matched.

### Track 2: VORTEX — Non-Normal Memory–Noise Pareto Geometry
- **Core Object**: Under identical eigenvalue spectrum, explicit state/observation noise constraints, and controlled I/O budgets, characterize the Pareto frontier between lag-resolved memory capacity $m_\ell$ (total $M_L = \sum_{\ell=1}^L m_\ell$, tail $M_{\mathrm{tail}}$) and noise amplification $N$.
- **Gauge Subtlety & Sprint 01–02 Trajectory**: Pure similarity transforms $A' = S A S^{-1}$ inflate apparent non-normality norms without changing observable memory when $(B, C, Q)$ transform consistently. Sprint 01 enforces:
  1. $C = (0,1)$ vs. $C = I_2$ comparison on Jordan-like shear blocks $A_s = \begin{pmatrix} r & s \\ 0 & r \end{pmatrix}$,
  2. Output-variance normalized comparison,
  3. Similarity-transform negative control ($A' = SAS^{-1}, B' = SB, C' = CS^{-1}, Q' = SQS^\top \implies \Delta m_\ell = 0$),
  4. Preliminary $2\times 2$ input-dependent switching non-normal control ($A(0), A(1)$ individually stable yet alternatingly amplifying), bridging directly to Sprint 01 late / Sprint 02 switching SSMs $A(u_t)$ and finite-precision collapse.

### Track 3: HOLONOMY — Hidden Order Effect & Affine Update Commutators
- **Core Object**: Strictly distinguish **non-commutativity** ($AB \neq BA$) from **thermodynamic/informational irreversibility**, isolating the **Hidden Order Effect**:
  $$C(AB - BA)z = 0 \quad \text{(zero current observation gap)} \qquad \text{and} \qquad C P (AB - BA)z \neq 0 \quad \text{(separation under common future probe } P\text{)}.$$
- **Affine Learning Extension & Controls**: Extend linear operator holonomy to homogeneous-coordinate affine update operators $\widetilde{U}_i$ for quadratic losses $L_1, L_2$ with distinct minimizers $\mu_1 \neq \mu_2$, comparing linear commutator $[U_1, U_2]$ against full affine commutator $[\widetilde{U}_1, \widetilde{U}_2]$ and constructing zero-now / nonzero-later observables alongside three negative controls (commuting diagonal pair, non-commuting state-annihilated $[A,B]z=0$, and unobservable-subspace $\Delta z \neq 0$ with $C A^k \Delta z = 0\;\forall k \ge 0$).

---

## 3. Computational & Audit Discipline
1. **Compute Profile**: CPU-first execution (all Sprint 01 benchmarks complete in seconds/minutes on CPU); single-GPU auxiliary only in later sprints when needed.
2. **Numerical & Symbolic Rigor**: `float64` numerical computation paired with exact `SymPy` rational/algebraic verification.
3. **Falsifiability**: Every experiment script must execute both positive separation cases and explicit negative controls.
4. **Standardized Artifacts**: Unified JSON schema (`common/experiment_schema.py`), SHA-256 manifest verification (`common/audit_utils.py`), and zero AST `assert` statements (`AST assert == 0`) in production scripts.
5. **Single Source of Truth**: GitHub (`genta2223/project-atlas`) is canonical; `SYNC_CONTEXT.md` (≤ 200 lines) synchronizes state across Gemini, ChatGPT, and Antigravity.
