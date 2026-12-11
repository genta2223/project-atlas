# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Last Automated Sync (UTC)**: `2026-12-11T15:14:16+00:00`

---

## 1. Lineage & Predecessor Closure
- **Project JANUS** (`genta2223/project-janus`, JANUS-G / JANUS-I) is **permanently closed & frozen** at `v1.0.0-preprint` (commit `e5ce53f`, `51/51` SHA-256 PASS, Note publication ready). Do **not** modify `project-janus`.
- **Project ATLAS** (`genta2223/project-atlas`) is the dedicated successor repository implementing the **6-Persona Independent ToT Consensus** (Gemini × ChatGPT, 2026-12-11).

---

## 2. Unifying Proposition: Future Response Separation (FRS)
Even when two parameterizations or internal states match on current observables:
$$\mathcal{O}(z_1) = \mathcal{O}(z_2),$$
their dynamical responses under finite horizon $T < \infty$ and finite operational/noise/precision budget $E < \infty$ strictly separate:
$$D_{T,E}(z_1, z_2) > 0.$$

---

## 3. Three Ensemble Tracks & ToT Design Guardrails

1. **Track 1 — PRISM (Higher-Order Kernel Reorganization)**
   - **Target**: Match both initial output $f_0$ and initial NTK $K_0$ (hence $\dot{r}_0$), isolating higher-order NTK velocity $\mathscr{P}_2(\theta): r \mapsto DK(\theta)[-J^\top r]$ and directionality $\Gamma(\theta,r) = \frac{r^\top \dot{K} r}{r^\top r}$.
   - **Guardrail**: Naive 2-layer rescaling shifts $K_0$; Sprint 01 uses triple-product $f(a,b,c)=abc$ at $A=(1,1,2)$ vs $B=(\sqrt{x_*},\sqrt{x_*},2/x_*)$, $x_*=(\sqrt{33}-1)/2$, $y=0$, plus bilinear $f(a,b)=ab$ at $(1,2)$ vs $(2,1)$ as negative control.

2. **Track 2 — VORTEX (Non-Normal Memory–Noise Pareto Geometry)**
   - **Target**: Under identical spectrum, state/obs noise $(q,R)$, and I/O budget control, map lag memory $m_\ell$ ($M_L, M_{\mathrm{tail}}$) vs noise amplification $N$ across $A_s = \begin{pmatrix} r & s \\ 0 & r \end{pmatrix}$.
   - **Guardrail**: Pure similarity transforms $A'=SAS^{-1}$ inflate apparent non-normality without changing $m_\ell$ (enforced as negative control). Connects to Sprint 02 switching SSMs $A(u_t)$ & finite-precision collapse.

3. **Track 3 — HOLONOMY (Hidden Order Effect & Affine Commutators)**
   - **Target**: Distinguish **non-commutativity $\neq$ irreversibility**; prove zero current gap $C(AB-BA)z=0$ with nonzero future separation $CP(AB-BA)z \neq 0$, plus homogeneous affine update holonomy $[\widetilde{U}_1, \widetilde{U}_2]$ vs linear $[U_1, U_2]$ for quadratic losses $(\mu_1 \neq \mu_2)$.
   - **Guardrail**: Three mandatory negative controls — (i) commuting pair, (ii) $[A,B]\neq 0$ with $[A,B]z=0$, (iii) $\Delta z \neq 0$ trapped in unobservable subspace $CA^k\Delta z = 0\;\forall k \ge 0$.

---

## 4. Engineering & Quality Rules
- **Compute**: CPU-first (all Sprint 01 scripts run in seconds on CPU); single-GPU auxiliary only when justified in Sprint 02+.
- **Rigor**: `float64` + `SymPy` exact proof + mandatory positive & negative controls in every script.
- **Audit**: Unified schema (`common/experiment_schema.py`), SHA-256 manifest (`audit/sha256_manifest.txt`), and **`AST assert == 0`** across all runtime Python files.

---

<!-- AUTO_STATUS_START -->
## 5. Latest Execution Status — Sprint 01 Baseline (`GO`)

- **Ensemble Verdict**: `PASS` | **Gate Decision**: **`GO`**
- **Quality Audits**: `AST assert == 0` across `7` Python files (`PASS`); SHA-256 manifest `100% PASS`.

### Track 1: PRISM (`results/prism/sprint01_prism.json`) — `PASS` / `GO`
- **Exact $t=0$ Match (SymPy)**: $f_A = f_B = 2.0$, $K_A = K_B = 9.0$, $\dot{r}_A = \dot{r}_B = -18$.
- **Exact Higher-Order Separation**: $\dot{K}_A = \Gamma_A = -96.0000$ vs $\dot{K}_B = \Gamma_B = -87.2853$ ($\Delta\dot{K}_0 = -8.7147$).
- **Finite-Time ODE ($t \in [0,1]$, `DOP853`, `rtol=1e-12, atol=1e-14`)**:
  - $\max_t |r_A(t) - r_B(t)| = 1.701070e-01$ at $t = 0.8975$; $L_2$ distance $= 1.331117e-01$.
  - Threshold crossing shift ($r=0.5$, $t_B - t_A$): `-8.711244e-02` s (Model B converges faster due to milder NTK decay).
- **Negative Control (`f=ab`, `(1,2)` vs `(2,1)`)**: $\max_t |r_1 - r_2| = 0.00e+00$ (`PASS`).

### Track 2: VORTEX (`results/vortex/sprint01_vortex.json`) — `PASS` / `GO`
- **216-Grid Lyapunov Sweep ($L=100$)**:
  - Reference ($r=0.95, q=10^{-3}, R=10^{-3}, C=I_2$): normal $s=0$ gives $M_L = 0.9989$, $M_{\mathrm{tail}\ge 20} = 0.1422$, $N_{\mathrm{state}} = 20.51$; sheared $s=1$ lifts $M_L = 1.9940$, $M_{\mathrm{tail}\ge 20} = 0.8216$ at $N_{\mathrm{state}} = 2073.14$ (`9` non-dominated Pareto points in slice).
- **Mandatory Controls**:
  - Readout $C=(0,1)$ is completely blind to shear ($\Delta M_L = 0$), whereas $C=I_2$ & variance-normalized $C$ unlock full Jordan memory.
  - Similarity transform negative control: non-normality $\|AA^\top - A^\top A\|_F$ inflated by **`10000.00x`**, while $\max_\ell |\Delta m_\ell| = 1.11e-16$ (`PASS`).
  - $2\times 2$ Switching preview ($r=0.75, s=2.0$): $\rho(A_0)=\rho(A_1)=0.75 < 1$, yet alternating product reaches effective per-step radius **`2.2500 > 1`** ($\sigma_{\max}(20) = 1.106e+07$).

### Track 3: HOLONOMY (`results/holonomy/sprint01_holonomy.json`) — `PASS` / `GO`
- **Linear Exact Proof ($\mathbb{Q}$, invertible $\det A = \det B = 1/4$)**:
  - Current gap $C(AB-BA)z = 0.0$; future probe gap $CB(AB-BA)z = 1/8 = 0.125000$.
- **Homogeneous Affine SGD Updates ($\widetilde{U}_1, \widetilde{U}_2, \mu_1 \neq \mu_2$)**:
  - Pure translation holonomy ($[U_1,U_2]=0$): current gap `0` $\to$ future probe gap `+0.500000`.
  - Coupled Hessian + center holonomy ($[U_1,U_2]\neq 0$): current gap `0` $\to$ future probe gap `+0.031250`.
- **Negative Controls**: `3/3` (`PASS` — commuting, $[A,B]z=0$, and unobservable $\ker\mathcal{O}(C,A)$ up to $k=25$).
<!-- AUTO_STATUS_END -->

---

## 6. Next Sprint (Sprint 02) Handoff Priorities
1. **PRISM**: Multi-sample / finite-width neural network $(f_0, K_0)$-matched perturbations & empirical $\mathscr{P}_2 / \Gamma$ spectrum.
2. **VORTEX**: Input-dependent switching SSM $A(u_t)$ memory-vs-instability frontier and float64/float32/float16 precision-collapse threshold.
3. **HOLONOMY**: Multi-step curriculum / mini-batch order holonomy with partial readout masking and finite-horizon observability Gramian bounds.
