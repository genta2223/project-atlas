# Project ATLAS — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Usage**: Copy-paste this entire file (<200 lines) to synchronize **Gemini / ChatGPT / Antigravity**.
> **Canonical SSOT**: `https://github.com/genta2223/project-atlas` (`main`)
> **Current Mode**: **PURE DISCOVERY PHASE** — Paper/Preprint/Review Mode **STRICTLY FROZEN** (`Discovery-to-Review Gate: 49/100 LOCKED`, unlock requires $\ge 85/100$, $\ge 15/20$ all 5 axes, 0 fatal disqualifiers, 2 consecutive new-evidence passes).
> **Last Automated Sync (UTC)**: `2026-12-11T16:45:30+00:00`

---

## 1. Lineage, Unifying Proposition (FRS), & Audit Discipline
- **Predecessor**: `genta2223/project-janus` frozen at `v1.0.0-preprint` (`e5ce53f`, `51/51` SHA-256 PASS). Never touch `project-janus`.
- **Proposition (FRS)**: Even when current observables match $\mathcal{O}(z_1)=\mathcal{O}(z_2)$, responses under finite horizon $T<\infty$ & finite precision/noise/step budget $E<\infty$ separate: $D_{T,E}(z_1,z_2) > 0$.
- **Meta-ToT (`meta/tot_ablation_log.md`)**: Round 1 caught `6/6` fatal gauge/confounder traps in Sprints 01–02. **ToT Round 2 (Anti-Consensus) Gemini blind pre-commitment locked** (`meta/independent_predictions/tot_round2_gemini_blind.md`, `meta/exploration_ablation.jsonl`: provisional `56/100 LOCKED` [axes `9/6/13/15/13`], Impossible $\eta$ Window $\Delta(m^2+5)/(8|b|)\ge 1$, Anti-Consensus *Rescue-then-Destruction Paradox* `96%` escape $\to$ `90%` blow-up, proposed `E4-1..E4-3`; **ChatGPT blind response PENDING**; official gate file kept at `49/100 LOCKED`). Sprint 03 registries: `5` predictions & `6` anomalies.
- **Audit Status**: CPU-first (`float64` + `SymPy` + PyTorch `float64`), **`AST assert == 0`** across `15` `.py` files (`PASS`), SHA-256 manifests (`audit/sha256_manifest.txt`, `sprint02`, `sprint03`) **`53/53` (100% PASS)**, zero `.tex`/`.pdf` paper files.

---

## 2. Sprints 01–02 Foundation Summary (Commits `6106269` $\to$ `709cd28`)
- **Sprint 01 (`PASS/GO`)**: PRISM $f=abc$ exact $(f_0,K_0)=(2,9)$ match with $\dot{K}_A=-96 \neq \dot{K}_B=-87.2853$; VORTEX `216`-grid Lyapunov memory-noise Pareto + `10000x` similarity gauge invariance (`1.11e-16`); HOLONOMY invertible $C[A,B]z=0, CB[A,B]z=1/8$ + $3\times 3$ homogeneous affine $[\widetilde{U}_1,\widetilde{U}_2]$.
- **Sprint 02 (`4/4 Gates PASS` — Technical Litmus)**: PRISM-QG qualitative split ($\Gamma_R=2 \to L=0$ vs $\Gamma_E=0 \to L=0.5$, escape slope `0.5017`, quantized freeze $|b_0|<\Delta/(4\eta a_{\max}^2)$); PRISM×HOLONOMY MLP consolidation (`Delta_L` cut `10x`, Lie bracket $r=0.999998$); VORTEX×HOLONOMY exact $s_c=1-r^2$, same-histogram `4.10e+08x` amplification, DQE vs NRG; Held-out Confirmation Spearman L0 `0.030` $\to$ L1 `0.262` $\to$ L2 `0.417` $\to$ L3 `0.907` (BAcc `0.551` $\to$ `0.924`).

---

<!-- AUTO_STATUS_START -->
## 3. Sprint 03 Pure Discovery Results — Break with History (E1) $\to$ Diagnose with Noise (E2) $\to$ Break Our Own Metrics (E3)

### E1 — History × Precision Fate Bifurcation & $\ell_2$-vs-$\ell_\infty$ Ranking Reversal (`results/sprint03/e1/sprint03_e1_history_precision.json`)
- **Part 1 (Single-Gate Affine History)**: $a=0$ fixed history ($b_0=0.004, \eta_h=0.5, \alpha=-0.016, \beta=0.020$) yields exact $b_{AB}=+0.007$ vs $b_{BA}=-0.002$ ($\Delta b=0.009=\eta_h^2(\beta-\alpha)$) with identical $f_0,J_0,K_0,r_0,\dot{r}_0$. At $\Delta=10^{-3}, \eta=0.05$: `AB_ONLY_SUCCESS` (AB escapes, BA trapped), whereas `float16` local ULP rescues both; lattice phase $\phi \in \{0..0.75\Delta\}$ shifts macroscopic boundary fates.
- **Part 2 ($\ell_2$ vs $\ell_\infty$ `RANKING_REVERSAL`)**: 2-channel gate $f=(a, a^2(b_1^2+b_2^2))^\top$, distributed $AB=(0,0.004,0.004)$ ($\Gamma_{AB}=6.40e-05, \|b\|_\infty=0.004$) vs concentrated $BA=(0,0.0055,0)$ ($\Gamma_{BA}=6.05e-05, \|b\|_\infty=0.0055$).
  - **`float64` Winner = AB**: ODE `4.7266s < 4.7424s` (GD step `96 < 97`).
  - **Quantized ($\Delta=10^{-3}$) Winner = BA (`RANKING_REVERSAL`)**: AB freezes permanently (`escaped=False`, $L=0.5$), while BA escapes (`escaped=True`, step `118`). Persists across **`4/4`** lattice phases (`20` reversal cells in 2D dispersion×$\Delta$ map, `10` 100% phase-invariant).

### E2 — Stochastic Escape Harmonic Law & Stagnation Diagnostics (`results/sprint03/e2/sprint03_e2_stochastic_escape.json`)
- **Part 1 (Stochastic Rounding vs Harmonic Theory, 200 trials/cond)**: Deterministic rounding freezes all $n_0 \in \{0..5\}$. Under Stochastic Rounding, $n_0=1$ escapes with prob `1.000`, showing heavy $1/n_0^2$ tail (std `13.0` vs $n_0=5$ std `6.2`; median total `119.0`, Q95 `142.0`) AND a systematic positive warm-up lag over static $a=1$ harmonic theory (`emp 14.8` vs `static 2.0` at $n_0=5$; `emp 48.4` vs `static 22.8` at $n_0=1$) caused by early $a_k < 1$ quadratic jump damping.
- **Part 2 (6-Mode Operational Diagnostic Matrix)**: Cleanly separates structural saddle $b_0=0$ (SR escape `0.00`, $a$-noise `0.00`, grad-noise `0.00`, $b$-noise `1.00`) from quantized freeze $b_0=0.002$ (SR escape `1.00`, grad-noise `0.96`).
- **Part 3 (History-Dependent Noise Direction Reversal)**: Sub-grid directional noise ($\sigma=0.12\Delta$) exhibits selective directional rescue advantage $\Delta P_{\mathrm{esc}} = +0.975$ on $H_1=(0,0.002,0)$ ($b_1$ vs $b_2$) and $+0.980$ on $H_2=(0,0,0.002)$ ($b_2$ vs $b_1$), while unannealed multiplicative/over-noise triggers post-escape quartic blow-up.

### E3 — Compositional Response Depth $d_{\mathrm{resp}}=m$ & Self-Metric Breakdown (`results/sprint03/e3/sprint03_e3_response_depth.json`)
- **Part 1 (SymPy Proof of $\Gamma_0$ Blindness)**: On $f_m(a,b)=(a, a^m b^2)^\top$ for $m \in \{2,3,4,5,8,16\}$, $R=(0,1)$ vs $E=(0,0)$ match on $f_0,J_0,K_0,r_0,\dot{r}_0$. For **`5/6` depths ($m \ge 3$)**, $\dot{K}_R(0)=0$ and **$\Gamma_R(0)=0=\Gamma_E(0)$ (100% false-negative collapse)**, with exact first separation $\frac{d^m}{dt^m}\Delta f_2|_{t=0} = m!$, while `DOP853` proves `100%` global convergence ($L \to 0$) for all $m$!
- **Part 2 (Triple Visibility Boundary & Unexpected Upstream Shelf Freeze)**:
  - On escaping quantized runs ($\phi=0$), detector recall rises from **$\Gamma_0$: `0.118`** to finite-step probes **`k=5`: `0.353` $\to$ `k=20`: `0.706` $\to$ `k=100`: `0.941`**.
  - Naive Taylor visibility $T_{\mathrm{vis}} \sim \Delta^{1/m}$ (`0.750s` at $m=16, \Delta=10^{-2}$) diverges from true ODE visibility **`1.300s`** ($-\ln(1-\Delta^{1/m}) \sim \ln m$), AND at $m=16$ steep target Hessian stiffness $\lambda_{\max}(H)\approx m^2+5=261 > 2/\eta=100$ ejects **`7/9` discrete runs** back to $L \approx 0.31..0.52$ *after* reaching $L \le 10^{-2}$ at step 75!

### Registered Anomalies (`discovery/anomaly_registry.jsonl`)
- **`ANOM-S03-E1-01` (`RANKING_REVERSAL_CONFIRMED`)**: l2-vs-l_inf Precision-Induced History Ranking Reversal (Gamma_AB > Gamma_BA Inverted by Quantization)
- **`ANOM-S03-E1-03` (`EXPLAINED_BY_EXISTING_THEORY`)**: Logarithmic Floating-Point Mantissa (float16) Rescues Small Gates Trapped by Uniform Fixed-Point Delta=1e-3
- **`ANOM-S03-E2-01` (`THEORY_DEVIATION`)**: Early Feature-Build Transient (a_k < 1) Adds Systematic Positive Lag Over Static Harmonic Escape Law
- **`ANOM-S03-E2-02` (`RANKING_REVERSAL_CONFIRMED`)**: History-Dependent Optimal Noise-Direction Reversal & Post-Escape Quartic Blow-Up Under Large Multiplicative/Over-Noise
- **`ANOM-S03-E3-01` (`METRIC_BLINDNESS_CONFIRMED`)**: Complete False-Negative Collapse of Gamma_0 and K_dot_0 for Response Depth d_resp = m >= 3
- **`ANOM-S03-E3-02` (`UNEXPECTED_ANOMALY`)**: Taylor Visibility Divergence (T_vis ~ ln m) & Discrete-Step Post-Convergence Limit-Cycle Rebound at Depth m = 16
<!-- AUTO_STATUS_END -->

---

## 4. Open Discovery Questions for Sprint 04 (Gate Still `LOCKED` — No Paper Writing)
1. Can an **$\ell_\infty$-ULP & upstream-shelf-aware multi-step probing operator** replace broken isotropic $\Gamma_0$ without knowing $d_{\mathrm{resp}}=m$ in advance?
2. Do **$\ell_2$-vs-$\ell_\infty$ ranking reversals** and **macroscopic upstream-shelf freezes** emerge naturally in deep ReLU/SiLU/SwiGLU or multi-layer quantized SSMs/Transformers?
