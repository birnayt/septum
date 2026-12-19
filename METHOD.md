# SEPTUM Method Specification (v0.2.0)

This document is the 1-to-1 mathematical specification of the locked SEPTUM v0.2.0 implementation across `src/septum/__init__.py`, `src/septum/solver.py`, `src/septum/_core.cpp`, `src/septum/reference.py`, `src/septum/cuda_backend.py`, `src/septum/tiling.py`, and `src/septum/result.py`. Every algorithmic constant, exponent, threshold, fallback, and guard matches the source code verbatim.

## 1. Input Contract and Canonicalization

Given `N` transcript entries `(x_i, y_i, g_i)` with optional axial coordinate `z_i`, optional non-negative integer prior label `p_i^0` (`0` = unassigned, `> 0` = nuclear or stain prior cell ID), and optional strictly positive weight `w_i` (default `w_i = 1`):

1. **Validation (`__init__.py`):** All coordinates and weights must be finite; `x`, `y`, `gene_id` (and optional `z`, `prior_cell_id`, `weights`) must be 1D arrays of equal length; `gene_id` and `prior_cell_id` must have integer dtype and be non-negative; `weights` must be strictly positive; `backend` must lie in `{"auto", "cpu", "cuda", "reference"}`; `n_threads` must be a non-bool integer (`int` or `np.integer`) with `n_threads >= 1`; if `gene_names` is supplied, `max(gene_id) < len(gene_names)`. Invalid input raises `ValueError`.
2. **Trivial sizes:** If `N == 0`, returns empty arrays. If `N < 3` or the 2D coordinate span `S_xy = hypot(ptp(x), ptp(y)) <= 0`, every entry returns `cell_id = 0` and `posterior = 1.0` (and `p0 = 1.0` internally).
3. **Gene compaction:** Active gene IDs are compacted to `0..G-1` with per-gene weight sums `f_g = sum_{i: g_i = g} w_i`. After canonical row sorting, `W_tot = sum_i w_i` (sequential canonical sum) and `p_g = f_g / max(W_tot, eps)` (`eps = 1e-12`).
4. **Centering and canonical row ordering (`solver.py`):** Coordinates are median-centered (`x_c = x - median(x)`, `y_c = y - median(y)`, and `z_c = z - median(z)` when `z` is provided with `std(z) > 0`, else `0`). To ensure invariance to both row permutation and gene-ID relabeling even when equal-frequency genes share identical binned `(x, y)` coordinates, each gene is assigned a relabel- and scale-invariant spatial-moment signature rounded to `10` decimal places (preventing `1e-16` summation-order drift):
   - `g_mx = round(sum_{g_i=g} w_i x_{c,i} / (f_g S_xy), 10)`
   - `g_my = round(sum_{g_i=g} w_i y_{c,i} / (f_g S_xy), 10)`
   - `g_mr2 = round(sum_{g_i=g} w_i (x_{c,i}^2 + y_{c,i}^2) / (f_g S_xy^2), 10)`
   Rows are sorted with `np.lexsort((g_mr2[g], g_my[g], g_mx[g], f_g[g], w, z_c, y_c, x_c))`.

## 2. Scale Normalization and Local 2D Density

Let `k_g = min(20, N - 1)` and `k_d = min(10, k_g)`.

- **Unique-site aggregation for binned assays:** If adjacent sorted rows share identical `(x_c, y_c)` coordinates and the number of unique 2D sites `U` satisfies `3 <= U < N`, weights are summed per unique site (`w_u`), and `k_s = min(10, min(20, U - 1))` nearest-neighbor distances `r_{u, k_s}` are queried on the `U` sites. Otherwise (`U == N`), `k_d`-NN is queried directly on the `N` entries. The metric `k_g`-NN graph `nn2` is always queried on the `N` entries.
- **Characteristic length `R_0`:** Set `R_0 = median(r_{i, k_d})` (or `median(r_{u, k_s})` for unique sites), falling back to the median of strictly positive values or `S_xy / sqrt(N)` (or `S_xy / sqrt(U)`) if zero. Normalize `x_n = x_c / R_0`, `y_n = y_c / R_0`, and all 2D distances by `R_0`.
- **Unbiased local weighted 2D intensity and smoothing:** Excluding self, for each point (or unique site):

$$
\lambda_i = \max\!\left(\frac{k_d - 1}{k_d} \frac{W_{i, k_d}}{\pi \max(r_{i, k_d}, 10^{-6})^2},\; \varepsilon\right), \qquad \varepsilon = 10^{-12}.
$$

  Smoothed log-density uses an isotropic Gaussian kernel of bandwidth `h = 1.0` (in `R_0` units) over the `k_g`-NN neighborhood (excluding self):

$$
\tilde{\ell}_i = \frac{w_i \ln \lambda_i + \sum_{j \in \mathcal{N}_{k_g}(i)} w_j \exp(-d_{ij}^2 / 2) \ln \lambda_j}{w_i + \sum_{j \in \mathcal{N}_{k_g}(i)} w_j \exp(-d_{ij}^2 / 2)}.
$$

  When `U < N`, `lambda_u`, `tilde_ell_u`, and `r_{u, k_s}` are broadcast back to all entries sharing site `u`.
- **Effective tissue area and reference rate:** Let `a_i = w_i / max(lambda_i, eps)` and `a_cap = percentile_95(a)`. With `a_i^cap = min(a_i, a_cap)`, define `A_eff = max(sum_i a_i^cap, eps)` (sequential canonical sum) and `lambda_ref = W_tot / A_eff`, excluding empty margins outside the tissue.

## 3. Local Inhomogeneous-Poisson Null Calibration and Prior Concordance

Rather than relying on a single dataset-wide homogeneity switch, SEPTUM evaluates local density and transcriptional structure directly on 2D `k_g`-NN local density maxima `m in M` of `tilde_ell` (falling back to a strided subset of ~64 points if `M` is empty). When `|M| > 8,000`, `M` is deterministically thinned with `stride = max(1, |M| // 8,000)` (yielding `8,000`–`15,999` evaluated maxima) via `SO(2)`-invariant centroid-centered radial-rank striding (ranking by `round((x_n - x_bar)^2 + (y_n - y_bar)^2, 10)` with `mergesort`).

Let `Y_i = 2 ln max(r_{i, k_d}, 10^{-6})`, `N_eff = max(N_stat / k_d, 2)`, `z_crit = sqrt(2 ln max(N_eff, G, 20))`, and `z_crit,loc = sqrt(2 ln max(N, G, 20))`. For `k_d = 10`, the reference MAD-squared variance of `ln Gamma(10)` is `v_ref = 0.102624`; for `k_d != 10`, `v_ref = polygamma(1, k_d)`.

0. **Cell-density-adaptive mesoscale window (`k_meso,phys`):** Estimate characteristic transcripts per cell `m_cell`: when priors exist, `m_cell = median(w_pr) * max(0.85 * W_tot, W_pr) / max(W_pr, eps)`; when stain-free, `m_cell = max(100, pi * h_pre^2 * lambda_ref)` where `h_pre` is the density-only 2D correlation radius (`s_gene = 0`). Set `k_meso,phys = clip(round(3 * m_cell), 400, 4000)`. When `k_meso,phys > 400` and `N > 800`, thin the `N` transcripts by `stride_m = ceil(k_meso,phys / 400)` (so the effective ball size is quantized to `400 * stride_m`; column 0 of each query is set to `m` itself when `m` is not in the thinned set, dropping its nearest thinned neighbor) in radial-rank order so the `cKDTree` query size stays bounded at `k_q = min(400, N_thin - 1)` (preserving physical scale `~3` cells even on ultra-dense 5,000-gene panels; if `N_thin <= 400`, no thinning is applied). Otherwise `k_q = min(400, N - 1)`. Scale `lambda_meso,m` by `thin_scale = N / N_thin` and set `k_meso,eff = min(k_q * thin_scale, N - 1)`.

For each maximum `m`, query its `k_q` nearest 2D neighbors (chunked in batches of `4,096` maxima; if `k_q < 12`, both local z-scores are `0`):

1. **Isotropy-weighted detrended local density test (`z_sp,m`):** Normalize neighbor displacements `(dx, dy)` by the median ball radius `r_med` (`nth_element` at `k_q // 2`), compute normalized centroid offset `asym = hypot(mean(dx), mean(dy))` and continuous isotropy weight `iso_w = clip(1 - asym^2, 0, 1)`. Fit an ordinary least-squares plane to `Y` over `(dx, dy)` (diagonal stabilizer `1e-12`), take exact MAD `m_r = 1.482602 * median(|resid - median(resid)|)`, and set `v_loc = m_r^2`, `SE_v = sqrt(2 / (0.3675 * max(k_q / k_d, 2)))`, and `z_sp,m = ((v_loc / v_ref) - 1) * iso_w / SE_v`. Also record outer mesoscale density `lambda_meso,m = thin_scale * max(sum w_j / (pi * max(r_{k_q}, 1e-6)^2), eps)`.

2. **SO(2)-invariant four-quadrant unbiased two-sample `MMD^2` gene test (`z_gn,m`):** With inverse-variance weights `u_g = 1 / (p_g + 1 / G)` and global weighted single-edge variance `var_p = sum_g p_g^2 u_g^2 - (sum_g p_g^2 u_g)^2`, partition the `k_q` neighbors into an inner core of size `k_core = max(4, min(40, k_q // 4))` and an outer ring of size `k_q - k_core` (skipped when `G <= 1` or `k_q < 64`). Align four angular quadrants in the outer ring to the global centered 2D principal axis `(u_x, u_y)` of `(x_n, y_n)` (defaulting to `(1, 0)` when isotropic; a 180-degree sign flip merely permutes the four quadrants). For each quadrant `q` with `n_q >= 15` (else `z_q = 0`), compute the unbiased two-sample `u_g`-weighted (unit-row-count, ignoring per-entry `w_i`) `MMD^2` statistic `T_q = h_cc + h_qq - 2 h_cq`, pooled variance `var_pool = max(var_pooled, 0.5 * var_p, 1e-8)`, `SE_q = sqrt(2 var_pool) * (1 / k_core + 1 / n_q)`, and `z_q = T_q / max(SE_q, 1e-8)`. Set `z_gn,m` to the **second-smallest** of the four sorted `z_q` values.

3. **Regional-median Stouffer pooling and noisy-OR field (`s_loc,i`, `bf_gate,loc,i`):** Point-level `z_sp,m` and `z_gn,m` remain un-inflated to preserve exact upper-tail calibration. To recover statistical power on confluent tissues without leaking across sharp steps or tissue/noise boundaries, standardize `z_sp,s = (z_sp,m + 0.15 / stride_m) / 0.60` (conservative relative to the exact Poisson null median `-0.21` and `sd 0.55`, preventing positive drift at large `N`) and `z_gn,s = z_gn,m / 0.60` (zero offset so zero-inflated high-`G` panels with `mean <= 0` remain strictly conservative). With `tx_per_m = max(N / |M|, 1)`, choose `k_reg,sp = clip(round(12,000 / tx_per_m), min(12, |M|), min(max(12, min(200, round(0.08 * |M|))), |M|))` and (when `G > 1`) `k_reg,gn = clip(round(30,000 / tx_per_m), min(12, |M|), min(max(12, min(400, round(0.15 * |M|))), |M|))`. When `k_reg,sp >= 12` and `|M| >= 12`, compute `n_ind = max(k_reg * tx_per_m / max(k_meso,eff, 1), 1)` and regional-median Stouffer statistics `z_med = median(z_s[nm_reg]) * sqrt(2 * n_ind / pi)` separately for `sp` and `gn` (otherwise regional posteriors are set to `0` so point-level scores are never double-counted; similarly `s_gn,rg = 0` unless `G > 1` and `k_reg,gn >= 12`). With `sigma(t) = 1 / (1 + exp(-clip(t, -50, 50)))`, form point-level and regional posteriors against `z_crit,loc`, combine by noisy-OR `s_sp,m = 1 - (1 - s_sp,pt)(1 - s_sp,rg)`, `s_gn,m = 1 - (1 - s_gn,pt)(1 - s_gn,rg)`, `s_loc,m = 1 - (1 - s_sp,m)(1 - s_gn,m)`, and broadcast to all `N` molecules via noisy-OR over the `k_b = min(12, |M|)` nearest maxima: `s_loc,i = 1 - prod (1 - clip(s_loc,u, 0, 1 - eps))`, `lambda_meso,i = lambda_meso,nm_1(i)`, `bf_gate,loc,i = min(0, ln(max(s_loc,i, eps) / max(1 - s_loc,i, eps)))`. Summary diagnostics `z_space = max_m max(z_sp,m, z_med,sp)`, `s_space = max_m s_sp,m`, `s_gene = max_m s_gn,m`, `s_signal = max_m s_loc,m`, and `r_dens = s_space * max(0, v_obs - v_ref) / (max(0, v_obs - v_ref) + v_ref)` derive strictly from these local quantities.

4. **Prior canonicalization, paired annulus contrast, and physical-scale `f_cov` (`kappa_prior`):** Positive prior IDs are remapped to `1..C_pr` ordered by `(mean_x, mean_y, mean_z, -mass)` (recording original IDs for cross-tile stitching). Let `r_nuc,2d = max(median_i ||x_{n, i} - mu_{pr, 2d, p_i}||, 0.5)` be the unweighted median 2D nuclear radius. For each non-prior transcript within `max(1.5 * r_nuc,2d, 1.5)` of its nearest prior transcript, assign it to that nucleus's immediate outer annulus; across all nuclei `c` with `cnt_in >= 3` and `cnt_out >= 3` (requiring `>= 4` paired nuclei, else `z_pd = 0`), compute the paired `t`-statistic `z_pd = mean(Y_bar,out - Y_bar,in) / sqrt(var(Y_bar,out - Y_bar,in) / n_ok + eps)` and `s_pr,dens = sigma(0.5 * (z_pd^2 - z_crit,loc^2))`. Pairing eliminates macro-scale drift on curved inhomogeneous clouds (such as a Gaussian cloud with fake circles centered on random transcripts). Compute `s_pr,gene = sigma(0.5 * (max(0, z_pr)^2 - z_crit^2))` from the Cochran-Pearson Dirichlet-Multinomial overdispersion z-score of prior cells, and `s_pr,ev = 1 - (1 - s_pr,dens)(1 - s_pr,gene)`. Let `f_cov` be the fraction of upper-half `tilde_ell` maxima whose distance to the nearest prior transcript is `<= max(r_nuc,2d, 1.0)` (invariant to transcripts-per-cell panel density). When `s_pr,gene > s_gene`, raise `s_gene` to `max(s_gene, s_pr,gene * s_gene,glob)` and update `alpha_knn`. Then:

$$
\kappa_{\text{prior}} = \text{clip}\!\left(s_{\text{pr,ev}} \, f_{\text{cov}} \left((1 - s_{\text{gene}}) + s_{\text{gene}} \, s_{\text{pr,gene}}\right),\; 0,\; 0.99\right),
$$

   and `b_prior = ln((1 + kappa_prior) / max(1 - kappa_prior, 1e-3))`.

## 4. Continuous Anisotropic Axial (`z`) Scaling

When `z` is provided with `std(z) > 0`:

- **Prior-informed scale (`w_z,pr`):** For `C_pr >= 2` and `kappa_prior > 1e-6`, compute within-nucleus weighted variances `var_xy,in`, `var_z,in` and nearest-neighbor nucleus semivariogram `var_z,b = 0.5 * mean((z_bar_c - z_bar_{nn1(c)})^2)`. Set `ICC_z = var_z,b / max(var_z,b + var_z,in, eps)` and `w_z,pr = ICC_z * sqrt(var_xy,in / var_z,in)`.
- **Stain-free scale (`w_z,sf`):** When `G > 1` and `s_gene > 1e-6`, take a deterministic centroid-centered radial-rank strided subset with `stride = max(1, N // 5000)` (for `SO(2)` rotation invariance) (yields between `5,000` and `9,999` points for `N >= 5,000`), let `m_z` be the median `|dz|` across their `k_d` 2D neighbors, and compare weighted `k_d`-NN gene homophily for `|dz| <= m_z` vs `|dz| > m_z`. With BIC posterior `s_zg = sigma(0.5 * (max(0, z_zg)^2 - z_crit^2))` and `ICC_z,sf = clip((r_close - r_far) / max(r_close - mu_p, eps), 0, 1)` (when `r_close > r_far`), set `sigma_z,sf = max(m_z * 1.482602 / sqrt(2), eps)` and `w_z,sf = s_zg * ICC_z,sf * (1 / sqrt(2)) / sigma_z,sf`.
- **Blend:** `w_z = kappa_prior * w_z,pr + (1 - kappa_prior) * w_z,sf`. If `w_z > 1e-6`, coordinates become `(x_n, y_n, z_c * w_z)` (`dim = 3`), the metric `k_g`-NN graph `(d_m, nn_m)` is rebuilt in 3D, `h_kde = max(median(d_{i, k_d}), 1e-6)`, and smoothed `tilde_ell` is recomputed using the same `compute_density_and_smooth` kernel (which applies the 2D `pi r^2` formula to the 3D `r_k` distances); note that `lambda_2` (2D) is retained for peak thresholding and `compute_log_affinities`. Otherwise `dim = 2` and `h_kde = 1.0`.

## 5. Scale-Invariant Seeding and Sparse Candidate Graph

1. **Correlation radius `h_mode`:** With `k_probe = min(200, N - 1)` (returning `1.5` if `k_probe < 12`) and deterministic centroid-centered radial-rank strided subset `stride = max(1, N // 4000)` (for `SO(2)` rotation invariance) (yields `4,000`–`7,999` points for `N >= 4,000`), query `k_probe + 1` neighbors split into rank shells `[1, 10, 20, 40, 80, 140, 201]` (capped at `k_probe + 1`; if `< 3` edges, return `max(1.0, median(d[:, -1]))`). Compute log-linear half-decay radius `r_dens,c` of `tilde_ell` autocorrelation (falling back to `max(1.0, radii[min(2, len - 1)])` if `v_0 <= eps`, or `max(1.0, radii[-1])` if never crossing `0.5 * v_0`) and (when `G > 1` and `s_gene > 1e-6`) `r_gene,c` of weighted same-gene excess; blend continuously `h_mode,sf = max(1.0, s_gene * r_gene,c + (1 - s_gene) * r_dens,c)`.
2. **Smooth scale blending:** With prior nuclei, let `r_nuc = max(median_i ||x_i - mu_{pr, p_i}||, 0.5 * h_kde)` (unweighted median over nuclear transcripts) and `d_nuc = max(median(d_nn1(mu_pr)), 2 * r_nuc)` (or `2 * r_nuc` when `C_pr == 1`). Blend `h_mode = kappa_prior * max(1.5 * r_nuc, 1.5 * h_kde) + (1 - kappa_prior) * h_mode,sf`, `sigma_iso = kappa_prior * max(1.25 * r_nuc, h_kde) + (1 - kappa_prior) * max(0.85 * h_mode, h_kde)`, and `sigma_surf,0 = kappa_prior * max(0.75 * r_nuc, 0.75 * h_kde) + (1 - kappa_prior) * sigma_iso`.
3. **Unanchored density peaks:** Local `k_g`-NN maxima of `tilde_ell` satisfying `lambda_2,i > lam_pk,base * exp(-bf_gate,loc,i)` where `lam_pk,base = (1 - kappa_prior) * lam_bg + kappa_prior * max(lam_cyto,ref, lam_bg)` when priors exist (`lam_cyto,ref` is the median `lambda_2` in the outer cytoplasmic annulus `[0.5 * r_nuc,2d, max(1.5 * r_nuc,2d, 1.5)]`, falling back to the full annulus or nuclear median if empty). Thus out-of-section cytoplasm-only cells remain detectable when nuclei are much denser than cytoplasm provided their own areal density is at least roughly `0.7x` that of perinuclear cytoplasm; sparser nucleus-less cells (`<= 0.5x`) fall below `lam_cyto,ref` when `kappa_prior` is high (see `CLAIM.md`) (and `lam_bg = 0.5 * lambda_ref` when stain-free) are sorted descending by `tilde_ell` (tie-break by canonical index). When `kappa_prior > 1e-6` and priors exist, peaks within `r_pr,sup = kappa_prior * max(2.0 * r_nuc, 1.0 * h_mode)` of any prior transcript are suppressed (suppressing within a nucleus's own body/arm without blocking un-nucleated neighbors at `~d_nuc`). Remaining peaks are greedily non-maximum-suppressed at radius `r_nms = max(h_mode, 1.0)`.
4. **Candidate slots (`K_cand = min(10, C)`):** Each transcript stores up to `K_cand` distinct candidate cells (1-indexed), initialized from (a) its own prior cell (`d_surf = 0`, `has_surf = True`), (b) up to `k_anc = min(64, N_anc)` nearest prior anchor transcripts (`d_surf = d_anc`, `has_surf = True`), and (c) nearest cell centroids (`d_surf = d_cen`, `has_surf = False`; note `d_surf = d_cen` still enters `T_surf` when `< 1e8`, while `has_surf = False` excludes it from the `sigma_surf` MLE). At `it >= 1`, slots refresh from the first 12 neighbors' dominant cells (`p >= 0.25`), evicting only non-prior slots with `p < 0.05`, setting temporary eviction-protection score `0.2 * p_dom`, and propagating `d_surf <- d_surf(j) + d_ij` with `has_surf = True` **only when** `has_surf(j)` is `True` and `d_surf(j) < 1e8` (else `d_surf = 1e9`, `has_surf = False`).
5. **Per-transcript effective signal envelope (`s_eff,i`, `bf_gate,i`):** When `C_pr > 0` and `s_pr,ev > 1e-6`, let `r_env = max(1.5 * d_nuc, 1.5 * sigma_iso, 1.0)`, `env_pr,i = exp(-0.5 * (d_anc,0(i) / r_env)^2)`, and `s_eff,i = 1 - (1 - s_loc,i) * (1 - min(1 - 1e-6, s_pr,ev * (0.5 + 0.5 * kappa_prior) * env_pr,i))`; otherwise `s_eff,i = s_loc,i`. Then `bf_gate,i = min(0, ln(max(s_eff,i, eps) / max(1 - s_eff,i, eps)))`.
6. **Initial posteriors (`it = 0`):** Initialize `P_0 = 1`, `P_fg = 0`. Prior transcripts receive `P_fg[i, 0] = kappa_prior`, `P_0[i] = 1 - kappa_prior`. Each unanchored peak seeds its `k_d + 1` nearest neighbors (first-come in sorted peak order) that are unassigned — overriding a prior transcript at `it = 0` only when `kappa_prior < 0.5` — assigning `P_fg = 0.8`, `P_0 = 0.2` where `P_fg[:, 0] < 0.5`. At `it == 0`, peak Gaussian parameters remain fixed at `(mu_init, sigma_iso^2 I)`.

## 6. EM-Sinkhorn Model and Log-Affinities

Outer EM is self-stopping (up to safety ceiling `max_outer = 250` iterations), stopping when `it >= 4` (on non-merge iterations) and hard-label flip fraction `< 1e-3`.

### 6.1 Log-Affinity Matrix (`L_0 = 0`, `L_{i, s}`)

With per-transcript local background rate `lambda_bg,i = max(lambda_bg, (1 - s_eff,i) * lambda_meso,i)`, for each active candidate `c = cand[i, s]` (inactive/empty slots receive `-1e9`):

$$
L_{i, s} = (\hat{\ell}_i - \ln \lambda_{\text{bg}, i} + b_{\text{gate}, i}) + T_{\text{spatial}}(i, c) + T_{\text{KDE}}(i, c) + T_{\text{gene}}(i, c) + b_{\text{prior}} \, I[p_i = c].
$$

- **Wiener-denoised density:** `ell_hat_i = median(ln lambda_2) + r_dens * (ln lambda_2,i - median(ln lambda_2))`.
- **Product-of-experts spatial term:** `T_mah = -0.5 * (x_i - mu_c)^T Sigma_c^{-1} (x_i - mu_c) - 0.25 * (ln det Sigma_c - median_a ln det Sigma_a)` and `T_surf = -d_surf(i, c)^2 / (2 * max(sigma_surf^2, 1e-8))` (when `kappa_prior > 1e-6` and `d_surf < 1e8`), combined as `T_spatial = kappa_prior * T_surf + (1 - kappa_prior) * T_mah`.
- **Bounded mean-field Potts KDE (`it >= 1`):** Over the `k_g`-NN graph using each neighbor's top-3 foreground posteriors (ignoring entries `<= 1e-4`, Gaussian kernel bandwidth `h_kde`, weight `w_j`), compute normalized leave-one-out posterior fractions `q_0(i)` and `q_c(i)` and set `T_KDE = 1.5 * (q_c(i) - q_0(i))`.
- **Hierarchical EB gene LLR with compartment shift and LOO:** Active when `G > 1` and `s_gene > 1e-6`. With `mu_{c, g} = sum_k q_{c, k} phi_{k, g}`, `m_{nuc, g} = exp(+0.5 * delta_g)`, `m_{cyto, g} = exp(-0.5 * delta_g)`, and `loo = w_i * P_prev[i, s]`:

$$
\theta_{c, g}^{(-i)} = \frac{\max(0, n_{c, g} - \text{loo}) + \alpha_{\text{within}} \mu_{c, g}}{\max(0, m_{c, \text{nuc}} - \text{loo}_{\text{nuc}}) m_{\text{nuc}, g} + \max(0, m_{c, \text{cyto}} - \text{loo}_{\text{cyto}}) m_{\text{cyto}, g} + \alpha_{\text{within}}},
$$

  `T_gene = w_i * (ln(theta_{c, g}^{(-i)} * m_{comp, g} / Z_{c, comp}) - ln p_{bg, g})`, where `Z_{c, comp}` is clipped to `[0.1, 10.0]`.

### 6.2 E-Step: Sparse Log-Domain Unbalanced Sinkhorn OT

Row marginals normalize exactly (`P_{i, 0} + sum_s P_{i, s} = 1`) in log-space with unconstrained background dual `v_0 = 0` and exponential underflow cutoff `-60.0` nats. Foreground cells apply the `C^0`-continuous upper-KL column dual update:

$$
v_c^{(t+1)} = \min\!\left(0,\; \gamma_{\text{OT}} \left(v_c^{(t)} + \ln b_c - \ln \max(M_c, 10^{-30})\right)\right), \qquad \gamma_{\text{OT}} = \frac{1}{1 + \text{var}_{\text{size}}},
$$

stopping when `max_c |v_c^{(t+1)} - v_c^{(t)}| < 1e-4` (max 16 iterations). For prior cells, `exp_fg = max(0.85 * W_tot, W_pr)`, `scale_pr = exp_fg / W_pr`, `var_size = max(Var(ln max(w_pr, 1)), 0.25)`, `cyto_shell = max(scale_pr - 1, 0.5) * max(median(w_pr), 1)`, and `b_c = exp(min(sqrt(var_size), 1.5)) * max(w_{pr, c} + cyto_shell, 10.0)`. Without priors, `var_size = 0.5` (`gamma_OT = 2/3`). Unanchored cells start at `b_c = 2 * max(W_tot / C, 10.0)` and update to `2 * max(m_c, median(m_active))` for `it >= 2`.

Outer posteriors apply adaptive oscillation-aware damping: starting at `eta = 1.0`, whenever `it >= 3` (non-merge) and `flip_frac > 1.02 * prev_flip_frac`, decay `eta <- max(0.15, 0.7 * eta)`; otherwise keep `eta` unchanged. Update `P <- (1 - eta) * P_prev + eta * P_sink`.

### 6.3 M-Step Updates

- **Cell geometry (ignoring `p <= 1e-8`):** Posterior mean `mu_c = (sum w p x + nu_0 kappa_prior mu_{init, c}) / (m_c + nu_0 kappa_prior)` and inverse-Wishart covariance `Sigma_c = (m_c S_c + nu_0 sigma_iso^2 I) / (m_c + nu_0)` with `nu_0 = dim + 4` and eigenvalues clipped to `[0.04, 16.0] * max(sigma_iso^2, 1e-4)`.
- **Smooth cell-mass pruning (`it >= 1` and final):** With base floor `m_base = max(3.0, 0.5 * k_d)`, unanchored cells require `m_c >= m_base` during `it <= 6` (so sub-peaks can grow and merge at `it in {3, 6}`) and `m_c >= m_min = max(m_base, kappa_prior * 0.25 * median(w_pr))` for `it > 6` and at final pruning when concordant priors exist (else `m_base`), while prior-backed cells always use `m_{min, pr} = (1 - kappa_prior) * m_base + kappa_prior * 1.0` (passed explicitly to `accumulate_moments_and_gaussians`). Dropped transcripts receive `cell_id = 0` and `posterior = P_0`.
- **Hybrid background intensity (`it >= 1`):** With `pi_0 <- 0.5 * pi_0 + 0.5 * clip((W_bg + 1) / (W_tot + 2), 1e-3, 0.999)`, `lam_bg,0 = lam_ref * exp(-sqrt(v_obs))`, `w_reg = 0.02 * W_tot`, `lam_bg,mle = (W_bg + w_reg) / (Area_bg + w_reg / lam_bg,0)`, and `lam_bg,loc <- 0.5 * lam_bg,loc + 0.5 * lam_bg,mle`: `lambda_bg = 0.5 * (pi_0 * lambda_ref + lam_bg,loc / e)`, `p_{bg, g} = (g_{bg, g} + G p_g) / (W_bg + G)`.
- **Nuclear/cytoplasmic shift (`it >= 1`):** When `has_prior`, `use_gene`, `W_nuc > 10`, and `W_cyto > 10`, with `alpha_d = min(max(alpha_knn, 0.5 * G), 1000)`, `delta_g = clip(kappa_prior * s_gene * ln(p_{nuc, g} / p_{cyto, g}), -3.0, 3.0)`, centered so `sum_g p_g delta_g = 0`.
- **Surface scale `sigma_surf` (`it >= 1`):** When `C_pr > 0`, `kappa_prior > 1e-6`, and total cytoplasmic weight with `has_surf == True` satisfies `W_s > 10`, 1D half-normal radial MLE (`w_prior = 0.15 * W_pr`), blended with `sigma_surf,0` via `kappa_prior`.
- **Marchenko-Pastur cell-type hierarchy:** Sparse CSR keeps entries with `p > 1e-4`. Initial `alpha_within = max(alpha_knn, 5.0)`. Re-fit at `it in {0, 1, 2}` and odd iterations while `final_flip >= 0.005`. Fallbacks return `K = 1` with `alpha_within = max(alpha_knn, 1e6)` (when `G <= 1`, `s_gene <= 1e-6`, or `C < 4`), `max(alpha_knn, 10.0)` (when fewer than `6` active cells have `m_c >= 5.0`), or `max(alpha_knn, 1.0)` (when `r_mp == 0`). On active cells with `m_c >= 5.0` and top `G_top = min(G, 384)` Pearson-overdispersed genes, compute row totals `n_s` and empirical frequencies `p_s` restricted to `G_top`, form centered residuals `Z_{c, g} = (X_{c, g} - n_s p_s) / sqrt(max(n_s, 1) p_s + 1)`, and retain `r_mp` eigenvalues of `Z^T Z / C_act` exceeding `(1 + sqrt(G_top / C_act))^2`. Set `K = max(1, min(r_mp + 1, 24, C_act // 3))`, seed deterministically via farthest-point selection on unit-normalized spectral rows starting from the maximum-norm cell, and run 10 synchronous sparse multinomial-mixture EM steps (`alpha_prior = clip(alpha_knn, 10, 500)`) with per-cell logit tempering `scale_c = alpha_prior / (alpha_prior + n_c)`. Estimate `alpha_within = clip((1 - rho_within) / max(rho_within, 1e-5), 5.0, 1e6)` from residual Pearson dispersion (df factor floored at `0.1`).
- **Fragment/peak merging (`it in {3, 6}` when `n_pk > 0`):** Let `elig_c = active_c and (kappa_prior * m_{nuc, c} < 1.5)` (returning early with `0` merges if fewer than `1` cell is eligible). Adjacent pairs where at least one endpoint is `elig` (never merging two concordant prior-anchored nuclei, including transitively in union-find; when merging an unanchored fragment into a prior-anchored cell, the prior-anchored cell stays root) with undirected `k_d`-NN edge count `ec >= 8`, combined mass `<= 2 * median(m_active)`, and median boundary `tilde_ell >= min(peak_a, peak_b) - ln(1.8)` are merged via union-find. When `use_gene` is `True`, merging requires strictly positive Dirichlet-Multinomial log-Bayes-factor (with `alpha_0` clamped to `[5.0, 200.0]`), ranked by `bf + 0.1 * ec`; when `use_gene` is `False`, all pairs passing the contact, saddle, and mass guards merge in descending `ec` order.

## 7. Determinism, Backends, Polygons, and Megascale Tiling

- **C++20 CPU (`_core.cpp`) & twin reference (`reference.py`):** All OpenMP loops use `schedule(static)` over disjoint rows; cross-row reductions run sequentially in canonical order (or per-cell canonical stable-sort + reduce in `build_cell_gene_csr`, using `int32_t` `indptr`). Every OpenMP include/pragma is guarded by `#ifdef _OPENMP`.
- **CUDA FP64 (`cuda_backend.py`):** Runs `compute_log_affinities`, `compute_kde_support`, and `solve_unbalanced_sinkhorn` in IEEE-754 float64 via PyTorch-CUDA (`index_add_` atomics). `backend="auto"` selects `cpu_cpp20` when compiled, falling back to `cuda_fp64` only when the extension is absent and `N >= 150,000` (otherwise `cpu_reference`).
- **Polygons (`result.py`):** Optional 2D GeoJSON uses `shapely.concave_hull(ratio=0.35, allow_holes=False)` when `>= 6` unique points are present and Shapely is installed, falling back to `scipy.spatial.ConvexHull`.
- **Megascale disjoint-core tiling (`tiling.py`):** Strictly a runtime/memory scaling path invoked when `N > 1,500,000` (and `backend != "reference"`). Partitions the bounding box targeting `450,000` core transcripts per tile (explicit-call safety floor `100`) with halo width `3.5 * median(d_nn1(mu_pr))` (when priors exist, subsampled to `<= 100,000` centroids) or `12.0 * r0_est` (from a `256 x 256` occupied-bin median histogram when stain-free), reducing `nx, ny` while tile width `< 3 * halo`. Stitching preserves complete unanchored cells across seams via four-level priority (`0` = background, `1` = halo tail of neighbor-core-owned unanchored cell, `2` = core of owned unanchored cell, `3` = core of prior-backed cell matched by original prior ID) and writes exact background posterior `P_0` on every unassigned transcript. Final positive IDs are renumbered compactly `1..C`. (When two adjacent tiles disagree on which core holds a seam-crossing unanchored cell's centroid, a small fraction of crossing cells can split; measured `2/143` on a 171k 4x5 stain-free grid.)

## 8. Surviving Dimensionless Constants Audit

| Symbol / Name | Value | Role |
|---|---|---|
| `_K_GRAPH`, `_K_DENS`, `_K_MESO`, `_K_MESO_MAX` | `20`, `10`, `400`, `4000` | Spatial k-NN degree, density neighborhood, and adaptive mesoscale ball bounds (`3 * m_cell`). |
| `_V_MAD_GAMMA10`, `_MAD_ARE`, `_MAD_TO_STD` | `0.102624`, `0.3675`, `1.482602` | MAD-squared reference of `ln Gamma(10)`, MAD efficiency, and Gaussian consistency factor. |
| `k_core`, quadrant min `n_q`, `k_b` | `min(40, k_q // 4)`, `15`, `12` | Core-vs-ring `MMD^2` ball split, quadrant minimum count, and noisy-OR broadcast degree. |
| `z_crit` floor | `20.0` | Minimum multiplicity argument in `sqrt(2 ln max(..., 20))` for small-`N` null control. |
| `_K_CAND`, `_K_ANC`, `_M_MAX_CAP` | `10`, `64`, `8000` | Candidate slots, nearest-anchor lookup count, and radial-strided local-null maxima target (`8,000`–`15,999` evaluated). |
| Regional-median Stouffer | `12000`, `2.5x`, `0.08`/`0.15`, `200`/`400`, `(+0.15/stride_m)/0.60` | Regional window targets, field-fraction caps, and CLT null standardization. |
| Paired annulus & `f_cov` | `1.5 * r_nuc,2d`, `>= 3`, `>= 4`, `r_nuc,2d` | Outer annulus radius, per-nucleus/paired counts, and physical-radius peak coverage. |
| Candidate refresh | `12`, `0.25`, `0.05`, `0.2` | Neighbor scan count, dominant-prob floor, eviction threshold, and new-slot protection factor. |
| `it = 0` seeding | `kappa < 0.5`, `0.8 / 0.2`, `0.5` | Prior-override switch, initial peak posterior split, and slot-0 guard at iteration 0. |
| `_K_PROBE`, `_PROBE_TARGET`, `z` stride | `200`, `4000`, `5000` | Rank-shell depth (`< 12 -> 1.5`) and strided probe targets (`N // target`). |
| `_G_TOP_MP`, `_K_TYPES_MAX`, `df` floor | `384`, `24`, `0.1` | Compute bounds for exact `eigh` MP spectrum, max mixture types, and residual df floor. |
| `alpha_prior`, `alpha_within` bounds | `[10, 500]`, `[5, 1e6]` | EM Dirichlet smoothing bounds (`1e-5` floor on `rho_within`). |
| `_AREA_PCT` | `95.0` | Percentile cap on `w_i / lambda_i` excluding empty margins. |
| `nu_0`, eigenvalue clip | `dim + 4`, `[0.04, 16.0] * var_0` | Inverse-Wishart degrees of freedom and covariance eigenvalue bounds (`var_0 >= 1e-4`). |
| `_BETA_KDE`, `Z` clip | `1.5`, `[0.1, 10.0]` | Mean-field Potts KDE coupling weight (nats) and compartment normalizer clip. |
| `exp_fg`, `var_size` (SF), `avg_cell_mass` floor | `0.85`, `0.5`, `10.0` | Initial foreground mass fraction, stain-free size variance, and capacity floor. |
| `var_size` floor, headroom cap, `cyto_shell` floor | `0.25`, `exp(1.5)`, `0.5` | Prior-mode size-variance regularization and upper-KL headroom bounds. |
| `_W_PRIOR_SIG`, `_W_REG_BG` | `0.15`, `0.02` | Empirical-Bayes prior mass fractions for `sigma_surf` and `lam_bg,loc`. |
| `W_nuc`/`W_cyto`/`W_s` guards | `10.0` | Minimum pool weights before updating `delta_g` and `sigma_surf`. |
| `m_base`, `min_cell_mass` | `max(3.0, 0.5 * k_d)`, `max(m_base, 0.25 * kappa * med(w_pr))` | Base floor (prior cells & `it <= 6`) and post-merge unanchored floor. |
| Merge guards | `1.5`, `ec >= 8`, `1.8`, `2.0 * med`, `[5, 200]`, `0.1` | Prior-mass eligibility, undirected edge count, saddle ratio, mass cap, `alpha_0` clamp, tie weight. |
| `_MAX_OUTER`, `_FLIP_TOL`, re-fit tol | `250`, `1e-3`, `0.005` | Outer EM safety ceiling, convergence tolerance, and hierarchy re-fit flip threshold. |
| `_MAX_SINK`, `_SINK_TOL`, exp cutoff | `16`, `1e-4`, `-60.0` | Inner Sinkhorn ceiling, dual tolerance, and log-space underflow cutoff (nats). |
| Adaptive damping | `1.02`, `0.7`, `0.15` | Non-monotone flip ratio trigger, decay factor, and damping floor. |
| `_DELTA_CLIP` | `3.0` | Symmetric bound on log-odds nuclear/cytoplasmic shift `delta_g`. |
| Initial spatial scales & `r_pr,sup` | `1.5`, `1.25`, `0.75`, `0.85`, `0.5`, `2.0 / 1.0`, `1.5` | Multipliers for `h_mode,pr`, `sigma_iso`, `sigma_surf,0`, `r_nuc` floor, `r_pr,sup`, `r_env`. |
| Numerical sparsity cutoffs | `1e-4`, `1e-8`, `1e-12` | CSR/KDE posterior cutoff, moment cutoff, and general epsilon. |
| Concave hull ratio | `0.35` | `shapely.concave_hull` ratio for optional GeoJSON polygon export. |
| `TILE_TRIGGER_N`, `TARGET_CORE_TX`, `HALO_FACTOR_R0` | `1,500,000`, `450,000`, `12.0` | Runtime/memory tiling thresholds (`3.5 * d_nn` with prior, `3 * halo` width guard, `256` histogram). |
