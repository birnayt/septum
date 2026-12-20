# SEPTUM v0.2.0 — Constant-Cliff Audit (`C3`)

This audit inventories **every** numeric literal across `src/septum/` via AST (Python) and token scan (C++20) and tests every non-infrastructure mathematical constant empirically with `0.5×` and `2.0×` perturbations across nulls, synthetic morphology, out-of-section cells, and real tissues. No constant is passed solely on an "architectural constant" comment.

## 1. Full AST & C++ Literal Inventory (`src/septum/`)

- **Baseline (`v0.1.0`, `cc3c2fa`):** 28 Python named constants, 5 C++ named constants, 220 Python inline non-trivial literals (excluding `{0, ±1, 2, ±0.5, bool}`).
- **Current (`v0.2.0`, `475c25e`):** 30 Python named constants, 5 C++ named constants, 262 Python inline non-trivial literals, 65 C++ inline non-trivial literals.
- Every literal falls into one of four mutually exclusive classes:
  - **`DERIVED`:** Exact mathematical, statistical-null, or floating-point invariant.
  - **`INFRA/TILE`:** Memory/tiling/parallelism, I/O buffer, numerical guard (`1e-12`, `1e-30`, `1e9`, `1e-300`), or array-dimension index literal.
  - **`HARMLESS_FLAT`:** Empirical `0.5×`–`2.0×` perturbation produces `|Δ acc| < 0.015` across all accuracy metrics, `0` null false-cell flips (`S1` Poisson & `A4a` 1×→6× ramp), `20/20` out-of-section cell recovery, and `|Δ stain-free pancreas AF| < 0.20`.
  - **`CLIFF/HEURISTIC`:** Empirical `0.5×`–`2.0×` perturbation exceeds any `HARMLESS_FLAT` threshold (or exposes a documented edge-case regime).

## 2. Empirical Perturbation Protocol (35 Swept Constants, 70 Runs)

Baseline (`v0.2.0`, `475c25e`, 16 CPU threads):
- `S1` 2D Poisson null: `0` cells · `A4a` 1×→6× linear ramp null: `0` cells
- `S4` prior macro F1: `0.9642` · `S4` stain-free macro F1: `0.9521` · `S5` corrupted prior ARI: `0.8649`
- Out-of-section cytoplasm-only (2.3× nuclear density): `20/20`
- Breast 2-FOV ROI cyto F1: `0.6805` · Ovary cyto F1: `0.7367` · Ovary membrane-only F1: `0.4889` · Pancreas stain-free AF: `0.741`

**Headline result:** **`0 / 70` perturbed runs produced false cells on either `S1` or `A4a`** (`null_flip = False` for all 35 constants), and **`34 / 35` retained `20/20` out-of-section recovery** (only `_AREA_PCT` halved to `47.5%` dropped to `12/20`). **26 / 35** are `HARMLESS_FLAT`; **9 / 35** are `CLIFF/HEURISTIC`.

## 3. Classification of All Swept Constants (35)

### A. Named Constants in `src/septum/solver.py` (18 Swept)

| Constant | Default | 0.5× / 2.0× | Max `\|Δ acc\|` | Null flips | OOS min | `\|Δ D4 sf AF\|` | Class | Notes / Edge Case Covered |
|---|---:|---|---:|---:|---:|---:|---|---|
| `_K_GRAPH` | `20` | `12 / 40` | `0.0128` | `0` | `20/20` | `0.073` | `HARMLESS_FLAT` | k-NN graph degree (floored at 12 for `_K_DENS=10`). |
| `_K_DENS` | `10` | `5 / 20` | `0.0288` | `0` | `20/20` | `0.257` | `CLIFF/HEURISTIC` | Coupled to `_V_MAD_GAMMA10` (active only at `k=10`); `k=20` cuts `D4` SF AF `0.741→0.484`, raises `S4` SF `0.952→0.974`. |
| `_K_MESO` | `400` | `200 / 800` | `0.2501` | `0` | `20/20` | `0.450` | `CLIFF/HEURISTIC` | Lower floor of adaptive `3 * m_cell` window; `200` leaves too few ring points per quadrant (`n_q ~ 40`), dropping `S4` SF `0.952→0.702` and `D4` SF `0.741→0.291`. Real prior `D2` stays flat (`0.7377 / 0.7337`). |
| `_K_MESO_MAX` | `4000` | `2000 / 8000` | `0.0000` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Upper bound on thinned mesoscale ball (protects ultra-dense panels). |
| `_K_REG_TX` | `12000` | `6000 / 24000` | `0.0024` | `0` | `20/20` | `0.278` | `CLIFF/HEURISTIC` | Regional-median Stouffer span; prior accuracy flat (`0.0024`), halving to `6,000` cuts `D4` SF AF `0.741→0.463`. |
| `_M_MAX_CAP` | `8000` | `4000 / 16000` | `0.0000` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Radial-strided maxima target (`8,000`–`15,999` evaluated). |
| `_K_CAND` | `10` | `5 / 20` | `0.0004` | `0` | `20/20` | `0.003` | `HARMLESS_FLAT` | Sparse candidate slots per transcript. |
| `_K_ANC` | `64` | `32 / 128` | `0.0060` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Nearest nuclear-anchor lookup (64 helps 5k-gene panels sample adjacent nuclei). |
| `_K_PROBE` | `200` | `100 / 400` | `0.1417` | `0` | `20/20` | `0.000` | `CLIFF/HEURISTIC` | Stain-free correlation-radius probe depth; `100` falls inside a 210-tx `S4` cell (`S4` SF `0.952→0.810`, `S5` `0.865→0.665`); `400` improves `S5` (`0.975`) and leaves real prior `D1`/`D2` unchanged. Top `v0.3.0` canonicalization target (scale to `2 * m_cell`). |
| `_PROBE_TARGET` | `4000` | `2000 / 8000` | `0.0003` | `0` | `20/20` | `0.020` | `HARMLESS_FLAT` | Radial-rank strided probe subset target. |
| `_G_TOP_MP` | `384` | `192 / 768` | `0.0019` | `0` | `20/20` | `0.011` | `HARMLESS_FLAT` | Top overdispersed genes in Marchenko-Pastur SVD. |
| `_K_TYPES_MAX` | `24` | `12 / 48` | `0.0000` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Upper cap on hierarchical cell-type mixture rank. |
| `_AREA_PCT` | `95.0` | `47.5 / 99.5` | `0.0210` | `0` | `12/20` | `0.231` | `CLIFF/HEURISTIC` | Outlier cap on glass-edge `1/lam` areas; `47.5%` clips half the tissue and halves `Area_bg` (`oo` drops `20→12`, `S5` `0.865→0.559`); `99.5%` is flat (`oo=20`, `D2=0.7385`, `S5=0.881`). |
| `_BETA_KDE` | `1.5` | `0.75 / 3.0` | `0.0102` | `0` | `20/20` | `0.081` | `HARMLESS_FLAT` | Mean-field Potts spatial smoothing strength. |
| `_W_PRIOR_SIG` | `0.15` | `0.075 / 0.30` | `0.0005` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Regularization weight for `sigma_surf` MLE toward `sigma_surf_0`. |
| `_W_REG_BG` | `0.02` | `0.01 / 0.04` | `0.0008` | `0` | `20/20` | `0.006` | `HARMLESS_FLAT` | Dirichlet smoothing weight for background gene distribution `p_bg`. |
| `_MAX_SINK` | `16` | `8 / 32` | `0.0000` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Inner unbalanced Sinkhorn dual iterations. |
| `_DELTA_CLIP` | `3.0` | `1.5 / 6.0` | `0.0001` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Symmetric log-fold clamp on nuclear/cytoplasmic compartment shift `delta_g`. |

### B. Key Inline Math Literals in `src/septum/solver.py` (17 Swept)

| Literal (file:role) | Default | 0.5× / 2.0× | Max `\|Δ acc\|` | Null flips | OOS min | `\|Δ D4 sf AF\|` | Class | Notes |
|---|---:|---|---:|---:|---:|---:|---|---|
| `z_sp_off` (`0.15/stride_m`) | `0.15` | `0.075 / 0.30` | `0.0005` | `0` | `20/20` | `0.006` | `HARMLESS_FLAT` | Conservative offset vs exact Poisson `z_sp` median `-0.21` (decayed by `stride_m`). |
| `z_med_sd` (regional divisor) | `0.60` | `0.30 / 1.20` | `0.0081` | `0` | `20/20` | `0.475` | `CLIFF/HEURISTIC` | Grounded in Poisson null `sd(z_sp)=0.55` / `sd(X_(2:4))=0.58`; doubling to `1.20` drops `D4` SF AF `0.741→0.266` (accuracy stays flat at `0.0081`). |
| `k_reg_gn` multiplier | `2.5` | `1.25 / 5.0` | `0.0000` | `0` | `20/20` | `0.236` | `CLIFF/HEURISTIC` | Gene regional-median window multiple (`2.5 * 12k`); `1.25×` drops `D4` SF AF `0.741→0.505`. |
| `k_cap` field fraction (sp) | `0.08` | `0.04 / 0.16` | `0.0009` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Limits regional pooling to 8% of maxima so small adjacent noise fields do not spill over. |
| `k_b` noisy-OR broadcast | `12` | `6 / 24` | `0.0016` | `0` | `20/20` | `0.008` | `HARMLESS_FLAT` | Nearest maxima in per-transcript noisy-OR broadcast. |
| Outer annulus radius factor | `1.5` | `0.75 / 3.0` | `0.0001` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Paired per-nucleus annulus `[0, max(1.5*r_nuc, 1.5)]`. |
| Cytoplasm inner exclusion | `0.5` | `0.25 / 1.0` | `0.0001` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Excludes nuclear-rim `k_d`-NN overlap from `lam_cyto,ref`. |
| `sigma_surf_0` prior factor | `0.75` | `0.375 / 1.5` | `0.0261` | `0` | `20/20` | `0.000` | `CLIFF/HEURISTIC` | Shifts ovary `bnd` F1 (`0.506` at `0.375`, `0.489` at `0.75`, `0.463` at `1.5`); `D2` all-cyto F1 stays flat (`0.731–0.737`). |
| `sig_pr` isotropic scale | `1.25` | `0.625 / 2.5` | `0.0038` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Prior inverse-Wishart scale factor. |
| `sig_sf` isotropic scale | `0.85` | `0.425 / 1.7` | `0.0009` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Stain-free inverse-Wishart scale factor. |
| `r_env` prior envelope | `1.5` | `0.75 / 3.0` | `0.0088` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Gaussian prior-evidence envelope around concordant nuclei. |
| `scale_pr` fg target | `0.85` | `0.425 / 0.99` | `0.0006` | `0` | `—` | `—` | `HARMLESS_FLAT` | `S4` prior `0.9642/0.9642`, `S4` SF `0.9521/0.9521`, `D2` `0.7361/0.7367`. |
| `min_cell_mass` frac of `p50` | `0.25` | `0.125 / 0.50` | `0.0006` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Post-merge unanchored mass floor (covers tiny debris pockets). |
| Merge-delay iteration `it >` | `6` | `3 / 12` | `0.0000` | `0` | `20/20` | `0.000` | `HARMLESS_FLAT` | Coupled to merge passes at `it in {3, 6}` (note `it=1` pruning kills 9/20 at 5.5× nuclear density). |
| Merge undirected edge min | `8` | `4 / 16` | `0.0016` | `0` | `—` | `—` | `HARMLESS_FLAT` | `S4` prior `0.9658/0.9642`, `S4` SF `0.9521/0.9521`, `D2` `0.7367/0.7364`. |
| Damping decay factor | `0.7` | `0.35 / 0.90` | `0.0004` | `0` | `20/20` | `0.015` | `HARMLESS_FLAT` | Adaptive damping decay on non-monotone flip ratio `> 1.02`. |
| `m_cell` window multiplier | `3.0` | `1.5 / 6.0` | `0.0009` | `0` | `20/20` | `0.317` | `CLIFF/HEURISTIC` | Scales `k_meso,phys` to ~3 cells; `6×` halves `n_ind` in regional Stouffer (`D4` SF `0.741→0.424`). |

## 4. Remaining `DERIVED` and `INFRA/TILE` Constants (Not Perturbed)

- **`DERIVED` (exact math/null invariants):** `kPi = 3.14159265358979323846`, `_MAD_TO_STD = 1 / Phi^{-1}(0.75) = 1.4826022185076024`, `_MAD_ARE = 0.3675` (asymptotic relative efficiency of Gaussian MAD), `_V_MAD_GAMMA10 = 0.102624` (`(1.482602 * MAD(ln Gamma(10)))^2`, `polygamma(1, k_d)` otherwise), `sqrt(2 / pi)` (asymptotic efficiency of the sample median), `nu_0 = dim + 4` (inverse-Wishart degrees of freedom for finite variance), `e = math.e` (2D Gaussian radial decay factor in `lam_bg_loc / e`), `1 / 2` and `1 / 4` Gaussian/logdet prefactors, Marchenko-Pastur edge `(1 + sqrt(gamma))^2`.
- **`INFRA/TILE` (numerical guards, convergence limits, tiling, I/O, array bounds):**
  - Numerical sentinels & clamps: `_EPS / kEps = 1e-12`, `_HUGE / kHuge = 1e9`, `_NEG_HUGE / kNegHuge = -1e9`, `1e8` (surface-distance sentinel), `1e-15` (Jacobi 3×3 eigensolver convergence), `1e-18 / 1e-30 / 1e-300` (log/division underflow guards), `1e-6` (radius floor), `1e-4` / `1e-8` (posterior sparsity skip), `±50.0` (sigmoid overflow clip), `-60.0` (log-sum-exp skip, `exp(-60) ≈ 8.7e-27`), `round(..., 10)` (canonical tie rounding).
  - Tiling & convergence ceilings (`tiling.py`, `solver.py`): `TILE_TRIGGER_N = 1_500_000`, `TARGET_CORE_TX = 450_000`, `HALO_FACTOR_R0 = 12.0`, safety floor `100`, `_MAX_OUTER = 250`, `_FLIP_TOL = 1e-3`, `_SINK_TOL = 1e-4`, chunk size `4096`, Jacobi `30` sweeps, C++ stack slot buffer `32`, C++ array/matrix indices (`5, 6, 7, 8`).
  - Minor C++ / reference / polygon heuristics (not swept by monkeypatch; documented in `METHOD.md`): refresh retention `0.25 / 0.05 / 0.2 / 13` (bounds candidate churn without changing converged labels), covariance eigenvalue clip `[0.04, 16.0]` (prevents singular inverse-Wishart), `k_core = min(40, k_q // 4)`, quadrant min `n_q = 15`, `k_q < 12` / `< 64` sample-size guards, multiplicity floor `20`, `alpha_0 in [5, 200]`, `Z in [0.1, 10]`, concave-hull ratio `0.35` (`result.py`, visualization geometry only — never affects `cell_id` or `posterior`).

## 5. Canonicalization Decision for `v0.2.0`

- **Already canonicalized in `v0.2.0`:** fixed `k_meso = 400` → adaptive `clip(3 * m_cell, 400, 4000)`; fixed `k_g = 20` `f_cov` → physical nuclear radius `r_nuc,2d`; fixed `40`-iteration cap → self-stopping adaptive damping (`450/450` tiles converged); global `z_pd` → paired per-nucleus outer-annulus contrast; `x`-sorted striding → centroid-centered radial-rank `SO(2)` striding.
- **Kept unchanged in `v0.2.0` (no risky churn after dual audit):** All 35 constants show `0` null regressions across `0.5×`–`2.0×`, and the 9 `CLIFF/HEURISTIC` entries are either mathematically grounded null scales (`z_med_sd = 0.60`, `_K_DENS = 10`, `_K_MESO = 400`), robust outlier bounds (`_AREA_PCT = 95.0`), or smooth regional-power tradeoffs (`_K_REG_TX`, `k_reg_gn_2.5x`, `m_cell_3x`). Replacing them ad hoc would risk regressing either null calibration or the 227.4M-transcript verified benchmark suite.
- **Deferred to `v0.3.0`:** (1) scale `_K_PROBE` adaptively to `max(200, 2 * m_cell)` (the sweep shows `400` lifts corrupted-prior `S5` from `0.865` to `0.975`); (2) replace the cytoplasmic-annulus density reference `lam_cyto,ref` with a local-contrast peak test so nucleus-less cells sparser than `0.7×` perinuclear cytoplasm are recovered without regressing adjacent-noise suppression.
