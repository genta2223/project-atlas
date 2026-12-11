# Project ATLAS

**Future Response Separation (FRS): Ensemble Geometry of Higher-Order Kernel Reorganization, Non-Normal Memory–Noise Frontiers, and Hidden Operator Holonomy**

- **Canonical Repository (SSOT)**: `https://github.com/genta2223/project-atlas`
- **Predecessor**: `genta2223/project-janus` (`v1.0.0-preprint`, commit `e5ce53f`, 51/51 SHA-256 PASS — closed and frozen)
- **Cross-AI Sync Summary**: [`SYNC_CONTEXT.md`](SYNC_CONTEXT.md) (≤ 200 lines, ready to paste across Gemini / ChatGPT / Antigravity)

---

## Unifying Proposition (FRS)

Even when two states or parameterizations satisfy exact current observable equivalence $\mathcal{O}(z_1) = \mathcal{O}(z_2)$, their future responses under finite horizon $T$ and finite budget $E$ separate:

$$D_{T,E}(z_1, z_2) > 0.$$

| Track | Code | Core Mechanism | Sprint 01 Baseline Script |
| :--- | :--- | :--- | :--- |
| **Track 1** | **PRISM** | Exact $(f_0, K_0)$-matched higher-order NTK drift $\mathscr{P}_2(\theta)$ & directionality $\Gamma(\theta, r)$ | `tracks/prism/sprint01_prism_exact_response.py` |
| **Track 2** | **VORTEX** | Non-normal lag memory $m_\ell$ vs. noise amplification $N$ Pareto frontier & switching amplification | `tracks/vortex/sprint01_vortex_memory_noise.py` |
| **Track 3** | **HOLONOMY** | Hidden Order Effect ($C[A,B]z=0,\; CP[A,B]z\neq 0$) & affine homogeneous commutator $[\widetilde{U}_1, \widetilde{U}_2]$ | `tracks/holonomy/sprint01_holonomy_hidden_order.py` |

---

## Repository Structure

```text
project-atlas/
├── README.md
├── SYNC_CONTEXT.md              # Cross-AI condensed synchronization summary (<= 200 lines)
├── DECISION_LOG.md              # Append-only architectural, ToT, and falsification log
├── research_charter.md          # Unifying FRS proposition & 3-track mathematical charter
├── common/
│   ├── experiment_schema.py     # Unified JSON schema, AST-assert checker, and validator
│   └── audit_utils.py           # SHA-256 manifest generation & verification utilities
├── tracks/
│   ├── prism/sprint01_prism_exact_response.py
│   ├── vortex/sprint01_vortex_memory_noise.py
│   └── holonomy/sprint01_holonomy_hidden_order.py
├── results/
│   ├── prism/sprint01_prism.json
│   ├── vortex/sprint01_vortex.json
│   ├── holonomy/sprint01_holonomy.json
│   └── ensemble/sprint01_summary.json
├── audit/
│   └── sha256_manifest.txt
└── scripts/
    └── update_sync_context.py   # Regenerates ensemble summary, SYNC_CONTEXT.md status, and SHA-256 manifest
```

## Quick Reproduce (CPU-Only)

```powershell
# Sprint 01 Exact Baselines
python tracks/prism/sprint01_prism_exact_response.py
python tracks/vortex/sprint01_vortex_memory_noise.py
python tracks/holonomy/sprint01_holonomy_hidden_order.py

# Sprint 02 Cross-Track Confluence & Integrated FRG Litmus (3 + 1)
python tracks/prism/sprint02_prism_qualitative.py
python tracks/holonomy/sprint02_prism_holonomy.py
python tracks/vortex/sprint02_vortex_holonomy.py
python ensemble/sprint02_frg_litmus.py

# Context Sync & SHA-256 / AST Audit
python scripts/update_sync_context.py --verify
```

