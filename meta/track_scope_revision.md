# Project ATLAS — Track Scope Revision & Post-Sprint 08 Decision Tree (`PRISM × VORTEX` Two-Axis Purification)

- **Effective Date**: `2026-12-12` (Post-Sprint 07 / ToT Round 6 Blind Consensus at `71/100 LOCKED`)
- **Baseline Commit**: `edf25bc`
- **Governance Principle**: In Pure Discovery Phase, when a pre-registered cross-track coupling hypothesis (`R5-P11` in `W3-A`: `|J_UV - J_VU| = 0.0000`, `|I_PVH| = 0.0014`) is empirically falsified, we do **not** invent contorted definitions to keep a 3-track narrative alive. Instead, we archive the falsified coupling cleanly, preserve all verified assets, and test whether the remaining two-axis core (`PRISM × VORTEX`) stands as a genuine unified mechanism or should split into independent studies.

---

## 1. Revised Track Operational Status

| Track | Previous Status (S01–S07) | Revised Status (S08+) | Operational Scope & Asset Preservation Policy |
| :--- | :---: | :---: | :--- |
| **Track 2: VORTEX** *(Quantized State-Space & Recurrent Memory)* | `ACTIVE` | **`ACTIVE_PRIMARY`** | Primary experimental core: **Write-Deficit** (sub-grid update loss) vs. **Retention-Corruption** (hold-phase state/disturbance drift) across $d=16$ `SSM / GRU / Quantized_LSTM` (`U1`) and exact 2D oblique **Iso-Memory** operators $A_{\lambda,\phi} = U_\phi \operatorname{diag}(1,\lambda) U_\phi^\top$ benchmarked against `Bounded_Directional_Rounding` (`arXiv:2610.15709`) and `Low_Discrepancy_Dither` (`arXiv:2609.39185`) (`U2`). |
| **Track 1: PRISM** *(Quantized Optimization & Auxiliary Memory Bits)* | `ACTIVE` | **`ACTIVE`** | Active mechanistic partner: strict layerwise `BF16 vs FP64` paired persistent-memory rescue ($I_M$ across `48` $L=8$ pairs in `U3-B`), closed PSFG impossibility window, and unified EF propagation operator $J_k = I - \eta H_k$ tested for zero-shot bidirectional transfer with VORTEX $J_k = A_k$ (`U3-A`). |
| **Track 3: HOLONOMY** *(Hidden Order & Non-Commuting Histories)* | `ACTIVE` | **`ARCHIVED_FROZEN`** | **Withdrawn from mandatory active cross-track coupling** following `W3-A` (`|I_PVH| = 0.0014`) and `Z2-C` LTI null pruning (`E_linear = 0.287 >= 0.194`). `U3-C` logs the final trajectory decay & TOST equivalence closeout ($\epsilon_J = 0.02$). **100% Asset Preservation**: all verified S01–S07 scripts, JSONs, CSVs, and SHA-256 manifests (`S01` $CB[A,B]z=1/8$, `S03` $\ell_2/\ell_\infty$ reversal, `W3-B` 7-way `1`-bit history proof `0.7675`) remain permanently frozen and audited. |

---

## 2. Explicit Post-Sprint 08 Continuation / Split / Freeze Decision Tree

To prevent endless exploratory drift or forced cross-track packaging, Sprint 08 results (`U1`, `U2`, `U3` against pre-registered thresholds `R6-P01..R6-P10`) map deterministically into one of three binding outcomes in ToT Round 7:

### `case_A` — `CONTINUE_UNIFIED_TWO_AXIS` (`PRISM × VORTEX` Unified Core)
- **Trigger Conditions (ALL must hold)**:
  1. **Role Factorization & Baseline Separation (`U1` + `U2`)**: `U1-A` separates Write-Deficit EF gain (`E10` on `W1N0`) from Retention-Corruption internal restoration (`W0N1`), AND `U2-A` proves clear regime separation (`>= 3.0x` undisturbed hold MSE advantage or normal-contraction $\times$ tangent-EF complementarity) over `Bounded_Directional_Rounding` (`arXiv:2610.15709`) and `Low_Discrepancy_Dither` (`arXiv:2609.39185`).
  2. **48-Pair BF16 Rescue Statistical Significance (`U3-B`)**: Paired 95% bootstrap CI for precision-rescue interaction $I_M$ (`momentum` or `sign_memory` vs `fixed_GD`) excludes `0.0` strictly above zero.
  3. **Genuine Bidirectional Operator Transfer (`U3-A`)**: The unified operator equation $s_{k+1} = J_k s_k + (I - J_k) r_k$ achieves zero-shot EF-benefit sign transfer accuracy `>= 0.75` in **both** directions (`VORTEX -> PRISM` and `PRISM -> VORTEX`) and is not trivially dominated on both directions by a 1-parameter update-ratio baseline.
- **Action**: Continue as a unified `PRISM × VORTEX` research program into ToT Round 7 Gate evaluation.

### `case_B` — `SPLIT_INTO_INDEPENDENT_STUDIES` (Decouple `VORTEX` and `PRISM`)
- **Trigger Conditions**:
  - Either `VORTEX` (`U1 + U2`: Write-vs-Hold factorization & Iso-Memory compensation law) **or** `PRISM` (`U3-B` + `Z3-A`: PSFG impossibility + 48-pair `BF16` persistent-bit rescue) succeeds cleanly on its own domain criteria, **BUT** `U3-A` bidirectional `PRISM <-> VORTEX` predictive transfer fails (`< 0.75` sign transfer accuracy in either direction, or adds zero mechanistic explanatory power beyond domain-local update ratios).
- **Action**: Formally split into **Study V** (*Write-vs-Hold Error Compensation in Quantized State-Space & Gated Recurrent Memory*) and **Study P** (*Precision–Stability Impossibility & Persistent Auxiliary Memory in Low-Precision Deep Optimization*), dropping cross-track unification claims (`Axis 5` retired by clean decomposition).

### `case_C` — `FREEZE_UNIFIED_HYPOTHESIS` (Pure Discovery Closeout Without Paper Unlock)
- **Trigger Conditions**:
  - `U2` fails to establish a distinct operational boundary beyond `Bounded_Directional_Rounding` (`arXiv:2610.15709`) + `Low_Discrepancy_Dither` (`arXiv:2609.39185`) + standard CANN/$\Delta\Sigma$ theory, **AND** `U3-B`'s expanded 48-pair `BF16 vs FP64` interaction $I_M$ 95% CI includes `0.0`.
- **Action**: Keep `Discovery-to-Review Gate` permanently `LOCKED`, archive the full negative/positive discovery ledger as an open reproducible benchmark, and initiate zero manuscript work.
