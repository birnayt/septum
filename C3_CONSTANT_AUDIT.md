# SEPTUM v0.3.0 — Constant-Cliff Audit (`C3`)

This audit inventories **every** numeric literal across `src/septum/` on locked `v0.3.0` source commit `eba780ad7280e644963231350a26c3aad0b0ae31` (via Python AST and C++20 token scan) and tests non-infrastructure constants empirically via `0.5×` and `2.0×` perturbations (`PYTHONDONTWRITEBYTECODE=1`, `importlib.invalidate_caches()` + full `solver` & package reload so every inline edit executes — verified by direct shifts in output metrics and internal diagnostics).

## 1. Fresh AST & C++20 Literal Inventory (`src/septum/` at `eba780a`)

- **Python named constants (`UPPER_CASE` numeric):** `30` (down from `31` after removing `_K_PROBE_MAX = 1200`).
- **C++20 named `constexpr` constants (`kCamelCase`):** `5`.
- **Non-trivial inline literals** (excluding `{0, 1, 2, -1}`): `312` Python, `57` C++20 (total `369`).
- **Constants removed in `v0.3.0`:** `1.02`, `0.7`, `0.15` (oscillation damping → harmonic `1 / (1 + n_osc)`), `0.15 / stride_m` and `0.60` (spatial `z_sp` empirical rescaling → analytical Cochran-DOF Fisher-`z`), `0.08` and `200` (separate spatial `k_cap` → unified `0.15` / `400`), `0.5` (`in_cyto` inner exclusion), `0.25` (post-merge `p50` unanchored floor), `it > 6` (pruning delay), and `_K_PROBE_MAX = 1200` (reuses `_K_MESO_MAX = 4000`).

## 2. Empirical vs Derived Provenance of Key `v0.3.0` Choices

- **`gene_w = 0.5` (empirical half-power gene LLR tempering)** and **`lam_bg_div = sqrt(e) ≈ 1.6487` (empirical local-background divisor):** Neither is derived analytically from first principles. Both are **empirical** choices retained because `0.5 / sqrt(e)` lifts real-tissue cytoplasm F1 and membrane-only stain F1 while keeping MECR below 5 µm Voronoi across dev, regression, and held-out datasets, trading `-1.4 pp` macro F1 / `-9.2 pp` background recall on conditionally independent synthetic `S4` (`0.965 / 0.734` at `1.0` vs `0.951 / 0.642` at `0.5`), `-5 to -6 pp` assigned fraction on unstained breast Rep1 / mouse brain vs `v0.2.0`, and lower per-cell completeness on isolated synthetic nucleus-less cells. Both are classified `HARMLESS_FLAT` under `0.5× / 2.0×` perturbation (`0` null flips).
- **`max(F_small, df_small)` lattice floor (derived null bound):** Algebraically equals `min(ln(F_big / F_small) - ln(df_big / df_small), ln(F_big / df_big))`, preventing hyper-uniform sub-Poisson lattices (`F_small << 1`, `F_big < df_big`) from inflating `z_sp`. Active on roughly half of Poisson-null maxima (shifting unthinned null mean from `-0.24` to `-0.67`, sd `0.90`); removes `45` false cells on 5%-missing 2D square lattices at a stain-free recall cost on real breast ROI (`0.430 -> 0.301` cytoplasm F1) and ovary ROI (`0.473 -> 0.230`).
- **Gate threshold `z_crit,m = sqrt(2 ln max(|M|, G, 20))` (Bonferroni over `|M|` evaluated maxima):** Replacing `|M|` with `N` shifts unanchored breast Rep1 seeds from `393` to `235` (`n_cells 2,100 -> 1,988`, `D1 0.6868 -> 0.6872`).
- **Contrast exponent `z_crit,loc * sqrt(psi_1)` (Bonferroni `Gamma(k_d)` excess):** `0.5×` yields `933` breast Rep1 seeds (`2,443` cells; more false cells in flat enclosed pockets); `2.0×` yields `187` seeds (`1,950` cells; fewer `G = 1` / sparse unanchored seeds); `0` null flips at both.
- **Merge mass ceiling `2.0 * median(m_ref)`:** `1.0×` drops `S4 0.9511 -> 0.9209` and `S5 0.9124 -> 0.7832` (`CLIFF/HEURISTIC`); `4.0×` lifts `S5 0.9124 -> 0.9500` (`d3_n 2,100 -> 2,081`). Switching `m_ref` to active prior-anchored cells (`~elig`) when non-empty prevents small fragments from splitting `700`–`1,500`-tx/cell prior cells (`83–88 -> 46–54`), trading `S5 0.954 -> 0.912` (unblended in `kappa_prior`; smoothing in `kappa_prior` is deferred to a future release).

## 3. Live `0.5× / 2.0×` Perturbation Sweep (34 Constants, 68 Runs, 204 Null Evaluations)

Baseline at `eba780a`: `null_fp = 0` (across `S1` 2D Poisson, `A4a` `1×→6×` linear ramp, `20%` same-gene optical re-detection), `S4 = 0.9511`, `S5 = 0.9124`, `OOS (1.0×/0.5×) = 20/20`, `D1 = 0.6868`, `D2_sf = 0.23`. **Summary:** **`0 / 204` null false positives**, `23` `HARMLESS_FLAT`, `11` `CLIFF/HEURISTIC` (classification triggers if `null_fp > 0`, `|ΔS4| > 0.03`, `|ΔS5| > 0.08`, `|ΔD1| > 0.03`, `OOS_1x < 16`, or `|ΔD2_sf| > 0.12`).

| Constant | Base | Class | Provenance | `0.5×` (`val`: null / `S4` / `S5` / `D1` / `D2_sf`) | `2.0×` (`val`: null / `S4` / `S5` / `D1` / `D2_sf`) |
|---|---:|---|---|---|---|
| `_K_GRAPH` | `20` | `HARMLESS_FLAT` | Graph degree | `10`: 0 / 0.9434 / 0.8421 / 0.6864 / 0.1152 | `40`: 0 / 0.9547 / 0.9631 / 0.6882 / 0.2668 |
| `_K_DENS` | `10` | `CLIFF/HEURISTIC` | Density scale | `5`: 0 / 0.9343 / 0.8771 / 0.6867 / 0.054 | `20`: 0 / 0.9448 / 0.5129 / 0.6871 / 0.067 |
| `_K_MESO` | `400` | `CLIFF/HEURISTIC` | Mesoscale base | `200`: 0 / 0.951 / 0.733 / 0.6872 / 0.0852 | `800`: 0 / 0.9511 / 0.9124 / 0.6869 / 0.4767 |
| `_K_MESO_MAX` | `4000` | `HARMLESS_FLAT` | Adaptive cap | `2000`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 | `8000`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `_K_REG_TX` | `20000.0` | `CLIFF/HEURISTIC` | Regional window | `10000.0`: 0 / 0.9511 / 0.9124 / 0.6869 / 0.1069 | `40000.0`: 0 / 0.9511 / 0.9124 / 0.6869 / 0.229 |
| `_M_MAX_CAP` | `8000` | `HARMLESS_FLAT` | Internal dimensionless | `4000`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 | `16000`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `_K_CAND` | `10` | `CLIFF/HEURISTIC` | Internal dimensionless | `5`: 0 / 0.9511 / 0.7766 / 0.6867 / 0.2333 | `20`: 0 / 0.9511 / 0.8645 / 0.6868 / 0.2282 |
| `_K_ANC` | `64` | `CLIFF/HEURISTIC` | Internal dimensionless | `32`: 0 / 0.9453 / 0.8669 / 0.6879 / 0.23 | `128`: 0 / 0.9511 / 0.8276 / 0.6871 / 0.23 |
| `_K_PROBE` | `400` | `HARMLESS_FLAT` | Probe floor | `200`: 0 / 0.9511 / 0.8506 / 0.6868 / 0.2053 | `800`: 0 / 0.9507 / 0.9062 / 0.6868 / 0.1353 |
| `_PROBE_TARGET` | `4000` | `HARMLESS_FLAT` | Internal dimensionless | `2000`: 0 / 0.951 / 0.9096 / 0.6868 / 0.2078 | `8000`: 0 / 0.9511 / 0.9068 / 0.6868 / 0.1951 |
| `_G_TOP_MP` | `384` | `HARMLESS_FLAT` | Internal dimensionless | `192`: 0 / 0.9511 / 0.9124 / 0.6871 / 0.23 | `768`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `_K_TYPES_MAX` | `24` | `HARMLESS_FLAT` | Internal dimensionless | `12`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 | `48`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `_AREA_PCT` | `95.0` | `CLIFF/HEURISTIC` | Margin quantile | `47.5`: 0 / 0.8625 / 0.7512 / 0.6867 / 0.2014 | `99.5`: 0 / 0.9497 / 0.8941 / 0.6862 / 0.2383 |
| `_BETA_KDE` | `1.5` | `HARMLESS_FLAT` | Internal dimensionless | `0.75`: 0 / 0.9541 / 0.9121 / 0.6848 / 0.2309 | `3.0`: 0 / 0.9401 / 0.8374 / 0.6812 / 0.2356 |
| `_W_PRIOR_SIG` | `0.15` | `HARMLESS_FLAT` | Internal dimensionless | `0.075`: 0 / 0.9509 / 0.9124 / 0.6871 / 0.23 | `0.3`: 0 / 0.9505 / 0.9124 / 0.6865 / 0.23 |
| `_W_REG_BG` | `0.02` | `HARMLESS_FLAT` | Internal dimensionless | `0.01`: 0 / 0.9509 / 0.9133 / 0.6869 / 0.23 | `0.04`: 0 / 0.9511 / 0.9122 / 0.6866 / 0.2304 |
| `_DELTA_CLIP` | `3.0` | `HARMLESS_FLAT` | Internal dimensionless | `1.5`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 | `6.0`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `_SINK_TOL` | `0.0001` | `HARMLESS_FLAT` | Internal dimensionless | `5e-05`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 | `0.0002`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `_FLIP_TOL` | `0.001` | `HARMLESS_FLAT` | Internal dimensionless | `0.0005`: 0 / 0.9511 / 0.9146 / 0.6868 / 0.2298 | `0.002`: 0 / 0.9508 / 0.9099 / 0.6869 / 0.2306 |
| `z_gn_sd` | `0.6` | `CLIFF/HEURISTIC` | Order-stat CLT scale | `0.3`: 0 / 0.9511 / 0.9124 / 0.6869 / 0.4865 | `1.2`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.1263 |
| `k_cap_frac` | `0.15` | `CLIFF/HEURISTIC` | Regional cap fraction | `0.075`: 0 / 0.9511 / 0.8901 / 0.6868 / 0.0983 | `0.3`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.2765 |
| `k_reg_gn_mult` | `1.5` | `HARMLESS_FLAT` | Regional gene window | `0.75`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.1294 | `3.0`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `m_cell_3x` | `3.0` | `CLIFF/HEURISTIC` | Cell-window factor | `1.5`: 0 / 0.9508 / 0.9124 / 0.6868 / 0.23 | `6.0`: 0 / 0.9511 / 0.9124 / 0.6873 / 0.4038 |
| `sigma_surf0_k` | `0.75` | `HARMLESS_FLAT` | Init surface scale | `0.375`: 0 / 0.9433 / 0.9119 / 0.6871 / 0.23 | `1.5`: 0 / 0.9536 / 0.9124 / 0.6824 / 0.23 |
| `r_pr_sup_k` | `2.0` | `HARMLESS_FLAT` | Prior suppression radius | `1.0`: 0 / 0.9507 / 0.9124 / 0.6867 / 0.23 | `4.0`: 0 / 0.9519 / 0.9124 / 0.6872 / 0.23 |
| `lam_bg_div` | `1.6487` | `HARMLESS_FLAT` | Empirical (bg divisor) | `0.8244`: 0 / 0.9449 / 0.9176 / 0.6784 / 0.1956 | `3.2974`: 0 / 0.9499 / 0.9104 / 0.6847 / 0.247 |
| `kappa_cap` | `0.99` | `CLIFF/HEURISTIC` | Upper logit cap (`0.99`) | `0.5`: 0 / 0.9499 / 0.9124 / 0.6316 / 0.23 | `0.999`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `var_size_floor` | `0.25` | `HARMLESS_FLAT` | Log-size variance floor | `0.125`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 | `0.5`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |
| `exp_fg_frac` | `0.85` | `HARMLESS_FLAT` | Init foreground fraction | `0.425`: 0 / 0.9476 / 0.9155 / 0.6868 / 0.23 | `1.7`: 0 / 0.9511 / 0.9142 / 0.6868 / 0.23 |
| `merge_saddle` | `1.8` | `CLIFF/HEURISTIC` | Merge saddle ratio | `0.9`: 0 / 0.9007 / 0.7892 / 0.6869 / 0.2555 | `3.6`: 0 / 0.9532 / 0.9549 / 0.6868 / 0.23 |
| `sig_pr_k` | `1.25` | `HARMLESS_FLAT` | Init isotropic scale | `0.625`: 0 / 0.9505 / 0.9124 / 0.6875 / 0.23 | `2.5`: 0 / 0.9513 / 0.9181 / 0.6868 / 0.23 |
| `gene_w_cpp` | `0.5` | `HARMLESS_FLAT` | Empirical (tempering) | `0.25`: 0 / 0.9331 / 0.8956 / 0.6882 / 0.2149 | `1.0`: 0 / 0.9648 / 0.9182 / 0.6811 / 0.2398 |
| `r_excl_cpp` | `0.5` | `HARMLESS_FLAT` | Sub-cell scale (`0.5 * r_loc`) | `0.25`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.1457 | `1.0`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.1252 |
| `df_floor_cpp` | `0.25` | `HARMLESS_FLAT` | Numerical guard (`INFRA/TILE`) | `0.125`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 | `0.5`: 0 / 0.9511 / 0.9124 / 0.6868 / 0.23 |

### Additional 4 Structural Sensitivity Probes (`eba780a`, base `nfp=0, S4=0.9511, S5=0.9124, D1=0.6868, D3=2100 cells / 393 seeds`)

| Probe | `nfp` | `S4` | `S5` | `D1` | `D3` cells (`seeds`) | Class |
|---|---:|---:|---:|---:|---|---|
| `gate_z_crit` (`|M| -> N`) | 0 | 0.9509 | 0.9124 | 0.6872 | 1,988 (`235`) | `CLIFF/HEURISTIC` (seed count) |
| `contrast_exp` (`0.5×`) | 0 | 0.9511 | 0.9124 | 0.6870 | 2,443 (`933`) | `CLIFF/HEURISTIC` (seed/pocket trade) |
| `contrast_exp` (`2.0×`) | 0 | 0.9527 | 0.9124 | 0.6877 | 1,950 (`187`) | `CLIFF/HEURISTIC` (seed/pocket trade) |
| `merge_ceil` (`2.0 -> 1.0`) | 0 | 0.9209 | 0.7832 | 0.6869 | 2,154 (`393`) | `CLIFF/HEURISTIC` (`S4/S5`) |
| `merge_ceil` (`2.0 -> 4.0`) | 0 | 0.9511 | 0.9500 | 0.6870 | 2,081 (`393`) | `CLIFF/HEURISTIC` (`S5`) |

## 4. Static Guard-Bound & Threshold Index (`gate_constant_inventory`)

| File | Values / Symbol | Class | Rationale |
|---|---|---|---|
| `src/septum/_core.cpp` | `0.25` (`df_s`/`df_b` floor), `0.0001` (`var_0` floor) | `INFRA/TILE` | NUMERICAL positivity/variance floors for degenerate tiny `k_eff` balls and covariance init (verified `HARMLESS_FLAT` at `0.125`/`0.5`). |
| `src/septum/reference.py` | `0.25` (`df_s`/`df_b` floor), `0.0001` (`var_0` & KDE sparsity cutoff) | `INFRA/TILE` | NUMERICAL twin-reference match of `_core.cpp`. |
| `src/septum/solver.py` | `0.0001` (`var0_pk`/`logdet_ref` floor), `0.1`, `10`, `1e-05`, `0.001`, `0.999`, `0.999999`, `0.005` | `INFRA/TILE` | NUMERICAL probability/variance/normalizer guards and MP re-fit gate (`0.005`). |
| `src/septum/solver.py` | `0.99` (`kappa_prior` cap) | `EXEMPTED` | NUMERICAL upper cap preventing infinite `b_prior_bonus`; empirically `CLIFF/HEURISTIC` if halved to `0.5` (`D1 0.6868 -> 0.6316`) because halving caps nuclear prior trust at 50%; flat between `0.99` and `0.999` (`0.6868`). |
| `src/septum/solver.py` | `0.25` (`var_size` floor), `-3` (`-_DELTA_CLIP`) | `HARMLESS_FLAT` | VERIFIED `HARMLESS_FLAT` in the live `0.5× / 2.0×` sweep above. |
| `src/septum/solver.py` | `_MAD_ARE` (`0.3675`) | `DERIVED` | MATHEMATICAL Gaussian asymptotic relative efficiency of the MAD (`1 / (2 * Phi^{-1}(3/4)^2 * ...)` = `0.3675`, kept for MAD-variance consistency). |
| `src/septum/solver.py` | `_MAX_SINK` (`16`) | `INFRA/TILE` | NUMERICAL inner Sinkhorn iteration cap (stops early when dual change `< _SINK_TOL = 1e-4`). |
| `src/septum/solver.py` | `_MAX_OUTER`, `_SINK_TOL`, `_FLIP_TOL` | `INFRA/TILE` | NUMERICAL convergence tolerances (`0.0001`, `0.001`) and safety ceiling (`250`). |
| `src/septum/tiling.py` | `TARGET_CORE_TX`, `HALO_FACTOR_R0`, `255` | `INFRA/TILE` | TILE runtime/memory scaling constants (`450000`, `12`, `256`-bin histogram clamp `255`). |
