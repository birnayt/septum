# SEPTUM v0.3.1 — C3 Constant-Cliff Audit

**Audited `src/` commit:** `6eed3928ec024fe57a11be962e92dfd4e28a88c3` (version `0.3.1` patch on `src/septum/solver.py` on top of `46da1ac`; deleted global paired-annulus literals `1.5`, `>= 3`, `>= 4`; reused `_K_ANC = 64` as the local prior DM neighbor count `_K_ANC_DM`, tracked below as a separate open `CLIFF/HEURISTIC` row -> **18** open rows; compiled C++20/OpenMP + reference + CUDA FP64 backends).

Every non-infrastructure constant and newly introduced literal is perturbed at `0.5x / 2.0x` (or structural endpoints) on the locked canary panel (`S4` prior F1/bg_recall, `S5` corrupted-prior ARI, `D1` breast ROI cytoplasm F1, `D2` ovary ROI stain-free cytoplasm F1, plus 3 null fields: 20k uniform Poisson, 20k `1x|4x` sharp step, and 5%-missing 2D square lattice). An internal diagnostic signature confirms whether each edit altered solver execution (`Moved`).

Classification rule: `CLIFF/HEURISTIC` if `null_fp > 0`, `max |delta acc| >= 0.02`, or `max |delta D2_sf| >= 0.02` (uniform `0.02` threshold across all accuracy and stain-free F1 metrics); otherwise `HARMLESS_FLAT` (or `INFRA/CAP` when an upper capacity ceiling is never reached on the small canary).

## 1. Constants Deleted or Replaced in v0.3.0 (vs v0.2.0 and earlier drafts)

| Constant / Literal | Former Value | Action | Replacement / Reason |
|---|---:|---|---|
| `_BETA_KDE` (`solver.py`) | `1.5` | **DELETED** | Unit-weight (`beta = 1`) background-anchored mode-normalized Dirichlet-Laplace KDE prior (`ln((k_c + k_z / k_d) / (k_mode + k_z / k_d))`). |
| `df_k` floor clamp (`_core.cpp`, `reference.py`) | `0.25` | **DELETED** | Strictly positive Pade `[0/1]` Cochran-DOF `1 / (1 + 6 * kappa_k / k_eff)`. |
| `merge_saddle` (`solver.py`) | `ln(1.8)` | **DELETED** | Gamma extreme-value saddle depth `sqrt(psi_1(k_d) * 2 * ln(max(min_ab / k_d, e)))`. |
| `r_excl` multiplier (`_core.cpp`, `reference.py`) | `0.5` | **DELETED** | Local median radius `r_excl = r_loc = exp(0.5 * y_med)`. |
| `z_gn_sd` (`solver.py`) | `0.60` | **REPLACED** | Exact `_SD_NORM_ORD2_4 = 0.6003793329` (`sd(Z_(2:4))` for i.i.d. `N(0, 1)`). |
| `z_sp` offset & divisor (v0.2.0) | `+0.15`, `0.60` | **DELETED** | Shell-averaged Welch-Satterthwaite log Fano-ratio (`z_sp_s = z_sp_m`). |
| Oscillation damping (v0.2.0) | `1.02`, `0.7`, `0.15` | **DELETED** | Robbins-Monro harmonic damping `1 / (1 + n_osc)`. |
| Unanchored mass/delay (v0.2.0) | `0.25`, `it > 6`, `0.5 * r_nuc` | **DELETED** | Expression-gated local-contrast peak threshold with uniform `m_base`. |
| `lam_bg_mix` (v0.2.0) | `0.5` arithmetic | **REPLACED** | Symmetric geometric mean `sqrt((pi_0 * lam_ref) * (lam_bg_loc / e))`. |

## 2. Empirical `0.5x / 2.0x` Constant-Cliff Sweep (`46da1ac`)

| Constant | Value | Class | `max |d_acc|` | `max |d_D2_sf|` | Null FP | Moved | Notes |
|---|---:|---|---:|---:|---:|:---:|---|
| `_K_DENS` | `10` | `CLIFF/HEURISTIC` | 0.0474 | 0.1351 | 0 | yes |  |
| `_K_GRAPH` | `20` | `CLIFF/HEURISTIC` | 0.0238 | 0.2475 | 0 | yes |  |
| `_K_MESO` | `400` | `CLIFF/HEURISTIC` | 0.0037 | 0.1083 | 0 | yes | Ovary stain-free F1 moves 0.418 -> 0.310 at 0.5x and 0.483 at 2.0x; open. |
| `_K_MESO_MAX` | `4000` | `INFRA/TILE` | 0.0000 | 0.0000 | 0 | no | Upper capacity/clip guard (not reached on the small canary). |
| `_K_REG_TX` | `20000.0` | `CLIFF/HEURISTIC` | 0.0000 | 0.1706 | 0 | yes |  |
| `_M_MAX_CAP` | `8000` | `INFRA/TILE` | 0.0000 | 0.0000 | 0 | no | Upper capacity/clip guard (not reached on the small canary). |
| `_K_CAND` | `10` | `CLIFF/HEURISTIC` | 0.1605 | 0.0042 | 0 | yes | Sparse OT / anchor capacity; halving truncates true neighbor slots. |
| `_K_ANC` | `64` | `CLIFF/HEURISTIC` | 0.1337 | 0.0000 | 0 | yes | Sparse OT / anchor capacity; halving truncates true neighbor slots. |
| `_K_PROBE` | `400` | `CLIFF/HEURISTIC` | 0.1561 | 0.1344 | 0 | yes |  |
| `_PROBE_TARGET` | `4000` | `CLIFF/HEURISTIC` | 0.0011 | 0.0382 | 0 | yes |  |
| `_G_TOP_MP` | `384` | `HARMLESS_FLAT` | 0.0001 | 0.0029 | 0 | yes |  |
| `_K_TYPES_MAX` | `24` | `INFRA/TILE` | 0.0000 | 0.0000 | 0 | no | Upper capacity/clip guard (not reached on the small canary). |
| `_AREA_PCT` | `95.0` | `CLIFF/HEURISTIC` | 0.3502 | 0.0320 | 0 | yes |  |
| `_W_PRIOR_SIG` | `0.15` | `HARMLESS_FLAT` | 0.0070 | 0.0000 | 0 | yes |  |
| `_W_REG_BG` | `0.02` | `HARMLESS_FLAT` | 0.0013 | 0.0024 | 0 | yes |  |
| `_DELTA_CLIP` | `3.0` | `HARMLESS_FLAT` | 0.0000 | 0.0000 | 0 | yes | Upper capacity/clip guard (not reached on the small canary). |
| `k_reg_gn_mult` | `1.5` | `HARMLESS_FLAT` | 0.0000 | 0.0004 | 0 | yes |  |
| `m_cell_3x` | `3.0` | `CLIFF/HEURISTIC` | 0.0001 | 0.0455 | 0 | yes |  |
| `kappa_cap` | `0.99` | `CLIFF/HEURISTIC` | 0.0501 | 0.0000 | 0 | yes | Flat on [0.95, 0.999] (max d_acc 0.0007); drops when halved to 0.495. |
| `sigma_surf_0` | `0.75` | `HARMLESS_FLAT` | 0.0028 | 0.0000 | 0 | yes |  |
| `h_mode_pr` | `1.5` | `HARMLESS_FLAT` | 0.0160 | 0.0000 | 0 | yes |  |
| `sig_pr` | `1.25` | `HARMLESS_FLAT` | 0.0182 | 0.0000 | 0 | yes |  |
| `merge_ceil` | `2.0` | `CLIFF/HEURISTIC` | 0.1509 | 0.1660 | 0 | yes |  |
| `half_cell_denom` | `2.0` | `HARMLESS_FLAT` | 0.0025 | 0.0000 | 0 | yes |  |
| `_K_ANC_DM` | `64` | `CLIFF/HEURISTIC` | 0.0000 | 0.0000 | 188 | yes | Reuses `_K_ANC` in a new role (`solver.py:1100`); sweep `16/32/64/128/256` moves `5%` dup `100k` fake nuclei `0/2/188/478/520` of `525`, two-zone `r=4` `0/0/22/92/505`, edge field `28/42/66/108/240`, and `16` shifts `204,605` pancreas rows. |
| `var_size_fl` | `0.25` | `HARMLESS_FLAT` | 0.0000 | 0.0000 | 0 | no | Not triggered on the tight synthetic canary (sig unchanged). |
| `exp_fg_frac` | `0.85` | `HARMLESS_FLAT` | 0.0060 | 0.0000 | 0 | yes |  |
| `contrast_exp` | `1.0` | `HARMLESS_FLAT` | 0.0006 | 0.0000 | 0 | yes |  |
| `merge_elig` | `1.5` | `HARMLESS_FLAT` | 0.0096 | 0.0000 | 0 | yes |  |
| `k_cap_frac` | `0.15` | `CLIFF/HEURISTIC` | 0.0000 | 0.1275 | 0 | yes |  |
| `sig_sf` | `0.85` | `CLIFF/HEURISTIC` | 0.1523 | 0.2106 | 0 | yes |  |
| `kde_pseudo` | `1/k_d` | `HARMLESS_FLAT` | 0.0056 | 0.0115 | 0 | yes | Laplace pseudo-count 1 / k_d. |
| `f_cov_radius` | `2.0` | `CLIFF/HEURISTIC` | 0.1007 | 0.0000 | 0 | yes | Nuclear diameter 2 * r_nuc_2d matching peak suppression. |
| `r_outer_mult` | `sqrt(2)` | `HARMLESS_FLAT` | 0.0068 | 0.0000 | 0 | yes | sqrt(2) * r_nuc_2d (outer radius of uniform disk with median radius r_nuc_2d). |
| `k_big_mult` | `2*k_g` | `CLIFF/HEURISTIC` | 0.0000 | 0.2597 | 0 | yes | 2 * k_g = 40 shell-averaged outer Fano window. |
| `gate_z_crit` | `|M|` | `HARMLESS_FLAT` | 0.0003 | 0.0000 | 0 | yes | Swept |M| -> N in z_crit_m. |
| `surface_offset` | `1.0` | `CLIFF/HEURISTIC` | 0.0450 | 0.0000 | 0 | yes | Additive `+1.0` in `T_surf = 1.0 - d / sigma_surf` (`_core.cpp:885`, `reference.py`, `cuda_backend.py:187`). Swept `0.0/0.5/1.0/1.5/2.0`: ovary F1 `0.574/0.698/0.743/0.756/0.757`, S4 bg_recall `0.896/0.859/0.780/0.716/0.654`. Exact 1D `Exp(b)` centering, whereas 2D Steiner mean is `-b/(R_n+b)`; open operating-point constant targeted for replacement by normalized shell density in v0.4.0. |

**Open `CLIFF/HEURISTIC` count on `6eed392`:** **18** (none closed as kept; `0` claimed provably irreducible; all open for derived replacement in follow-on versions). Total null false positives across the 46da1ac i.i.d. canary perturbation sweep: **`0`** (note: the separate `_K_ANC_DM` duplicate-null sweep above reports `0/2/188/478/520` fake nuclei kept of `525` at `5%` optical duplicates). Note: `contrast_exp` and `gate_z_crit` read flat on this canary panel (which has no packed-cell, noise-pocket, or unstained-tissue case) and remain queued for sweep on those regimes in v0.4.0.

### Note on `beta_g` and `surface_offset`
- `beta_g = max(1 - exp(-I_g), clip(1 - (C_act - 1) / T_g, 0, 1))` introduces no free scalar tuning constant, though its median/mass-weighted mean on real tissue acts as a data-dependent temperature (`0.29/0.20` breast ROI, `0.36/0.60` pancreas, `0.61/0.61` breast Rep1, `0.91/0.82` synthetic `S4`). Against `beta_g = 1` (plain likelihood): pancreas F1 `0.619` vs `0.605`, ovary F1 `0.743` vs `0.736`, ovary MECR `0.0771` vs `0.0726`, breast Rep1 hybrid `0.491` vs `0.462`, control probes rejected `31/162` vs `23/162`.
- `surface_offset = 1.0` (above) is an added operating-point constant (`CLIFF/HEURISTIC`) replacing the deleted `-0.5 * d^2 / sigma^2` Gaussian form (which had mean `-1` in 2D). The next major version targets deriving this level directly from the normalized shell density `m_c exp(-d / b) / (2 pi b (R_n + b))` against `lambda_bg`.

## 3. Derived Mathematical Constants & Static Guard-Bound Index

| File | Symbol / Literal | Class | Rationale |
|---|---|---:|---|
| `src/septum/solver.py` | `_SD_NORM_ORD2_4` (`0.6003793329`) | `DERIVED` | Exact `sd(Z_(2:4))` for i.i.d. `N(0, 1)` (Godwin 1949). |
| `src/septum/solver.py` | `_MAD_ARE` (`0.3675`) | `DERIVED` | Gaussian asymptotic relative efficiency of MAD. |
| `src/septum/solver.py` | `_MAD_TO_STD` (`1.4826022185076024`) | `DERIVED` | `1 / Phi^{-1}(0.75)`. |
| `src/septum/solver.py` | `_V_MAD_GAMMA10` (`0.102624`) | `DERIVED` | `(1.482602 * MAD(ln Gamma(10)))^2`. |
| `src/septum/solver.py` | `_MAX_OUTER` (`250`), `_MAX_SINK` (`16`) | `INFRA/TILE` | Safety iteration ceilings (self-stopping EM / Sinkhorn). |
| `src/septum/solver.py` | `_SINK_TOL` (`1e-4`), `_FLIP_TOL` (`1e-3`) | `NUMERICAL` | Inner Sinkhorn and outer damped-flip convergence tolerances. |
| `src/septum/_core.cpp`, `reference.py`, `cuda_backend.py` | `1e-4` (`0.0001`), `1e-12`, `1e-300`, `1e-10`, `1e-30` | `NUMERICAL` | Division-by-zero, `sigma_surf` floor (replacing `sigma_surf^2 >= 1e-8`), `log`, and Cholesky ridge/pivot guards. |
| `src/septum/solver.py` | `0.1`, `10.0`, `0.25`, `0.999`, `0.999999`, `1e-5`, `1e-6`, `1e-3`, `0.005`, `50.0` | `NUMERICAL` | Compartment normalizer bounds, `var_size` floor, log-odds/probability stability clamps, `sigma_surf` floor, and sigmoid/eviction overflow guards. |
| `src/septum/tiling.py` | `TARGET_CORE_TX` (`450000`), `HALO_FACTOR_R0` (`12`), `255` | `INFRA/TILE` | Tiling memory/core-size target, halo factor, and uint8 grid coordinate clamp. |
