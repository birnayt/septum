# Changelog

All notable changes to SEPTUM are documented here.

## [0.2.0] - 2026-12-19

### Improved
- **Physical-scale prior coverage (`f_cov`):** Evaluates prior-nucleus peak coverage within the physical 2D nuclear radius `r_nuc,2d` (instead of fixed `k_g = 20` neighbors), preventing `kappa_prior` collapse on ultra-dense 5,006-gene panels (`~900` transcripts/cell) and lifting Xenium Prime Skin ROI cytoplasm F1 from 0.464 to 0.717 (+25.2 pp).
- **Density-adaptive local-null scale & regional-median Stouffer pooling:** Scales the local-null window `k_meso,phys` continuously to `clip(round(3 * m_cell_est), 400, 4000)` transcripts via `SO(2)`-invariant radial-rank thinning (`k_q <= 400`, quantized to `400 * stride_m`), thins evaluated maxima to 8,000–15,999, and pairs un-inflated point-level tests with regional-median Stouffer pooling (decaying the `+0.15 / stride_m` offset under thinning). Preserves 0.0% (0 cells) on all 18 homogeneous, smooth inhomogeneous, rotated, and extreme-panel nulls (including 1.4M Poisson and curved Gaussian clouds with random-transcript-centered fake nuclei) while lifting stain-free assigned fraction across real tissues (see `README.md` for paired accuracy).
- **Paired per-nucleus annulus density contrast:** Compares each prior nucleus against non-prior transcripts in its own immediate outer annulus `[0, max(1.5 * r_nuc,2d, 1.5)]` instead of global pooled residuals, closing the curved-cloud density-biased fake-nuclei edge case.
- **Cytoplasmic-annulus-anchored unanchored seeding & mass floor:** Smoothly shifts the unanchored peak threshold from `lam_bg` (stain-free) to the median density in the outer cytoplasmic annulus `[0.5 * r_nuc,2d, max(1.5 * r_nuc,2d, 1.5)]` (keeping out-of-section cytoplasm-only cells detectable even when nuclei are much denser than cytoplasm, provided their own areal density is at least ~0.7× perinuclear cytoplasm; sparser nucleus-less cells (≤ 0.5×) are dropped with trusted nuclei), and applies the density-scaled post-merge unanchored floor `max(m_base, 0.25 * kappa_prior * median(w_pr))` only after `it > 6` (while passing `min_mass_pr` explicitly so small prior-anchored cells are never pruned by the unanchored floor). Cuts adjacent-noise false cells with prior from 7–20 to 0–2 across mixed-tissue tests.
- **Self-stopping adaptive oscillation-aware damping:** Replaces unconditional Frank-Wolfe damping at 0.25 with adaptive decay (`0.7×` only when flip fraction rises) and raises the safety iteration ceiling from 40 to 250, cutting typical iterations by 30–40% (9–15 iterations on real ROIs with nuclei; 35–43 stain-free on breast and pancreas).
- **Exact `SO(2)` rotation invariance above 4,000 transcripts:** Replaces `x`-sorted strided probe subsets in `_estimate_correlation_radius` and stain-free `w_z,sf` with centroid-centered radial-rank striding (283k breast 37° rotation ARI 0.941 → 1.000000, 0 assignment flips).
- **Wider surface anchor lookup:** Increases `_K_ANC` from 32 to 64 on all prior nuclear transcripts so dense 5,000-gene panels sample multiple adjacent nuclei.

### Fixed
- Passed `min_mass_pr` explicitly to `accumulate_moments_and_gaussians` (`_core.cpp`, `reference.py`) so small prior-anchored cells (e.g., infiltrating T cells) are never pruned by the density-scaled unanchored floor during EM.
- Lowered the merge early-return guard from `sum(elig) < 2` to `< 1` so a lone unanchored fragment can merge into its matching prior-anchored cell.
- Prevented double-counting point-level posteriors when `|M| < 12` in regional pooling.
- Added lower-edge boundary guards (`tx == 0`, `ty == 0`) to `tiling.py` centroid ownership against floating-point underflow.
- Passed explicit empty string index in `SegmentationResult.to_anndata()` when `n_cells == 0` to silence AnnData's `ImplicitModificationWarning`.
- Removed unused `*.hpp`, `*.cu`, and `*.svg` globs from `MANIFEST.in` for zero-warning `sdist` builds.

## [0.1.0] - 2026-12-19

- Initial release of SEPTUM: zero-tuning-knob 2D/3D spatial transcript-to-cell segmentation using sparse log-domain unbalanced Sinkhorn OT with local inhomogeneous-Poisson null calibration, deterministic C++20/OpenMP kernels, pure-Python/NumPy twin reference, optional FP64 CUDA backend, and haloed disjoint-core tiling.
