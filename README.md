# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

Version 0.3.0 combines a deterministic C++20/OpenMP solver with optional nuclear priors, a multi-scale Fano-ratio local noise model, expression-gated out-of-section seeding, and an optional FP64 CUDA backend. Every internal constant is documented in [METHOD.md](METHOD.md) and audited in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

## Highlights

- **Zero tuning knobs:** Scale, axial anisotropy, local-null window size, prior concordance, cell-type rank, compartment shifts, and background rates are inferred directly from each dataset.
- **Stronger membrane agreement and lower bleed:** On four new sealed blind tissues, SEPTUM beats 5 µm Voronoi on membrane-only F1 in 3 of 3 stained Xenium Prime regions, median IoU in 3 of 4, and MECR in 4 of 4 (and 23 of 23 datasets overall), while beating ProSeg 3.2.0 by 13 to 28 pp and Baysor 0.9.0 by 34 to 40 pp (4.1–9.6× and 3.5–4.5× faster).
- **Fast, deterministic, and scale-invariant:** Segments 1.04M transcripts in 8.1 s on 16 CPU threads (4.6× faster than Baysor 0.9.0, 12.4× faster than ProSeg 3.2.0), with bit-identical 1t vs 16t output, 37° rotation ARI 1.00000 on 283,358 real breast transcripts, and unconditional exact power-of-two scaling across 1e-160 to 1e+160.
- **Zero false cells on 137 of 137 tested noise inputs:** Returns 0 cells across all 20 homogeneous, smooth, and extreme-shape nulls (including sharp 1×→4× steps, sinusoidal stripes, and 1.4M Poisson), 4 optical re-detection nulls (up to 100% paired duplicates), 20 depth-preserving and rising-depth redraws, square lattices, a combined two-zone density step, and 90 small-N nulls.
- **Scales to full slides with 100% convergence:** Haloed disjoint-core tiling runs automatically above 1.5M transcripts, completing 234.3M unique real transcripts (238M counting regions beside parent slides) with 457 of 457 tiled runs converged and 0 NaNs (up to 63.1M transcripts in 13.6 min; 36.9 GB peak RSS).

![SEPTUM benchmark overview](figures/plate1_benchmark_overview.png)

## Installation

SEPTUM ships with a portable C++20 extension (OpenMP is detected automatically and disabled cleanly on single-threaded toolchains such as Apple Clang without `libomp`), plus a pure-Python/NumPy fallback.

```bash
pip install septum
# Optional: AnnData, Parquet/CSV I/O, and GeoJSON concave-hull polygons
pip install "septum[io,polygons]"
```

## Quick start

### Python API

```python
import septum

res = septum.segment(
    x=x,
    y=y,
    z=z,                              # optional 3D coordinate
    gene_id=gene_id,                  # non-negative integer gene indices
    prior_cell_id=nuclear_cell_id,    # optional; 0 = unassigned, >0 = nucleus ID
    weights=umi_counts,               # optional; for sparse binned assays
    n_threads=16,
    compute_polygons=False,
)

# 0 = extracellular background; 1..C = segmented cells
cell_ids = res.cell_id
posteriors = res.posterior
adata = res.to_anndata(gene_id, x, y, z=z, gene_names=gene_names)
```

### Command line

```bash
septum transcripts.parquet -o out_dir --threads 16 --anndata --polygons
```

The CLI auto-detects standard Xenium, CosMx, and MERFISH columns (including float, nullable integer, categorical, and bytes-with-null columns) and writes outputs atomically. Filter decoded transcripts by quality score (`qv`) or negative-control probes upstream when desired.

## How it works

SEPTUM treats segmentation as sparse log-domain unbalanced Optimal Transport with an unconstrained extracellular background sink. Full equations live in [METHOD.md](METHOD.md).

1. **Multi-scale local null calibration:** Normalizes coordinates by unconditional exact power-of-two scaling and median 10-NN distance, combining a quadratic-detrended log Fano-ratio test (with sub-Poisson lattice floor), a beyond-overlap four-quadrant MMD² gene test, and regional-median Stouffer pooling.
2. **Paired prior fusion and 3D scaling:** Evaluates prior concordance from paired per-nucleus outer-annulus contrast and Dirichlet-Multinomial overdispersion within the 2D nuclear radius. Axial coordinates scale continuously by intraclass correlation on unit-std `z` (excluding coincident-nucleus self-matches).
3. **Expression-gated seeding and Sinkhorn EM:** Uses enclosed four-quadrant MMD² evidence to admit out-of-section nucleus-less cells across packed and sparse tissues while suppressing flat pockets. Tracks 10 sparse candidates per transcript with shifted moment accumulation and harmonic oscillation damping until damped flip fraction drops below 0.001.

## Benchmarks

All CPU timings were measured on an x86_64 machine with 16 CPU threads. Machine-readable JSON files live in [benchmarks/](benchmarks/).

### Development regions: held-out stain agreement and specificity (16 CPU threads)

All prior-assisted methods ran with identical nuclear priors and strict 1-to-many precision. `MECR` is the mean Jaccard mutually exclusive co-expression rate across lineage marker pairs (lower is better); `Hybrid` is the fraction of cells expressing two or more mutually exclusive lineages.

| Dataset | Method | Cells | Assigned | Cyto F1 | Membrane F1 | Median IoU | MECR | Hybrid | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Xenium breast (283k tx, 1,839 nuclei) | 10x stain ref | 1,939 | 0.919 | — | — | 1.000 | 0.0244 | 0.227 | — |
|  | Voronoi 5 µm | 1,839 | 0.987 | 0.687 | — | 0.743 | 0.0282 | 0.263 | 0.07 |
|  | SEPTUM | 1,834 | 0.968 | 0.687 | — | 0.747 | 0.0261 | 0.234 | 2.29 |
|  | ProSeg 3.2.0 | 1,839 | 0.825 | 0.471 | — | 0.440 | 0.0281 | 0.132 | 38.78 |
|  | ProSeg 3.2.0 (no diff.) | 1,839 | 0.721 | 0.503 | — | 0.512 | 0.0248 | 0.104 | 32.86 |
|  | Baysor 0.9.0 (conf 0.8) | 2,251 | 0.996 | 0.482 | — | 0.597 | 0.0217 | 0.219 | 8.73 |
| Xenium ovary (174k tx, 622 nuclei) | 10x stain ref | 623 | 0.906 | — | — | 1.000 | 0.0874 | 0.730 | — |
|  | Voronoi 5 µm | 622 | 0.984 | 0.766 | 0.460 | 0.810 | 0.0947 | 0.767 | 0.04 |
|  | SEPTUM | 622 | 0.905 | 0.739 | 0.516 | 0.787 | 0.0784 | 0.707 | 1.72 |
|  | ProSeg 3.2.0 | 622 | 0.784 | 0.487 | 0.327 | 0.415 | 0.0837 | 0.481 | 25.12 |
|  | ProSeg 3.2.0 (no diff.) | 622 | 0.716 | 0.555 | 0.382 | 0.531 | 0.0692 | 0.297 | 16.83 |
|  | Baysor 0.9.0 (conf 0.8) | 1,125 | 0.997 | 0.462 | 0.305 | 0.636 | 0.0563 | 0.504 | 5.26 |
| Xenium pancreas (266k tx, 5,045 nuclei) | 10x stain ref | 5,338 | 0.770 | — | — | 1.000 | 0.0376 | 0.600 | — |
|  | Voronoi 5 µm | 5,045 | 0.893 | 0.627 | — | 0.650 | 0.0446 | 0.656 | 0.04 |
|  | SEPTUM | 4,949 | 0.891 | 0.619 | — | 0.650 | 0.0426 | 0.638 | 3.81 |
|  | ProSeg 3.2.0 | 5,042 | 0.815 | 0.461 | — | 0.390 | 0.0277 | 0.528 | 57.44 |
|  | Baysor 0.9.0 (conf 0.8) | 6,143 | 0.986 | 0.465 | — | 0.538 | 0.0400 | 0.524 | 10.33 |

On the 1.04M-transcript Xenium breast full FOV (7,011 nuclei), SEPTUM ran in 8.1 s (Cyto F1 0.677, IoU 0.738, MECR 0.0401), beating 5 µm Voronoi (0.675, IoU 0.734), Baysor 0.9.0 (0.459, 37.8 s), and ProSeg 3.2.0 (0.498, 100.9 s).

Without nuclei, SEPTUM assigns 33.0% on breast ROI (Cyto F1 0.301), 23.8% on ovary (Cyto F1 0.230), and 79.0% on pancreas (Cyto F1 0.365).

On unstained ROIs without nuclei it assigns 47.2% on breast Rep1, 85.4% on mouse brain, and 8.0% UMI fraction on a tiny 2 µm Visium HD patch.

### New sealed blind holdout (16 CPU threads)

Locked SEPTUM v0.3.0 was evaluated once on four newly sealed untouched tissues (CosMx FOV 20–22 at 0.18 µm/px, two disjoint 5,000-gene Xenium Prime lymph node regions, and 5,000-gene Xenium Prime ovary). All runs converged cleanly with 0 NaNs.

| Dataset | Tx (Genes) | Method | Cells | Assigned | Cyto F1 | Membrane F1 | Median IoU | MECR | Hybrid | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung FOV 20–22 | 2.81M (960) | Platform ref | 8,732 | 0.733 | — | — | 1.000 | 0.0749 | 0.570 | — |
|  |  | Voronoi 5 µm | 8,059 | 0.825 | 0.614 | — | 0.753 | 0.0892 | 0.654 | 0.6 |
|  |  | SEPTUM | 8,812 | 0.865 | 0.552 | — | 0.745 | 0.0797 | 0.597 | 34.4 |
|  |  | ProSeg 3.2.0 | 8,018 | 0.813 | 0.418 | — | 0.484 | 0.0750 | 0.520 | 142.9 |
| Xenium Prime lymph A | 1.45M (4,598) | Platform ref | 5,330 | 0.948 | — | — | 1.000 | 0.0421 | 0.164 | — |
|  |  | Voronoi 5 µm | 5,247 | 0.999 | 0.707 | 0.631 | 0.768 | 0.0404 | 0.182 | 0.3 |
|  |  | SEPTUM | 5,240 | 0.948 | 0.700 | 0.648 | 0.771 | 0.0370 | 0.134 | 12.0 |
|  |  | ProSeg 3.2.0 | 5,238 | 0.817 | 0.434 | 0.401 | 0.366 | 0.0295 | 0.102 | 115.2 |
|  |  | Baysor 0.9.0 | 21,658 | 0.997 | 0.357 | 0.364 | 0.574 | 0.0123 | 0.013 | 53.5 |
| Xenium Prime lymph B | 1.77M (4,619) | Platform ref | 6,692 | 0.951 | — | — | 1.000 | 0.0321 | 0.151 | — |
|  |  | Voronoi 5 µm | 6,574 | 1.000 | 0.700 | 0.645 | 0.774 | 0.0343 | 0.168 | 0.4 |
|  |  | SEPTUM | 6,576 | 0.954 | 0.698 | 0.662 | 0.777 | 0.0303 | 0.145 | 17.7 |
|  |  | ProSeg 3.2.0 | 6,558 | 0.815 | 0.422 | 0.401 | 0.358 | 0.0257 | 0.098 | 138.9 |
| Xenium Prime ovary | 846k (5,074) | Platform ref | 1,923 | 0.855 | — | — | 1.000 | 0.0250 | 0.031 | — |
|  |  | Voronoi 5 µm | 1,851 | 0.938 | 0.679 | 0.511 | 0.737 | 0.0303 | 0.048 | 0.2 |
|  |  | SEPTUM | 1,876 | 0.876 | 0.679 | 0.550 | 0.753 | 0.0243 | 0.025 | 7.4 |
|  |  | ProSeg 3.2.0 | 1,842 | 0.660 | 0.451 | 0.346 | 0.382 | 0.0229 | 0.016 | 66.5 |
|  |  | Baysor 0.9.0 | 7,090 | 0.989 | 0.279 | 0.243 | 0.575 | 0.0145 | 0.003 | 25.9 |

SEPTUM beats 5 µm Voronoi on membrane-only F1 in 3 of 3 stained Xenium Prime regions (+1.7 to +3.9 pp), median IoU in 3 of 4 regions, and MECR/hybrid in 4 of 4 (and beats the platform reference in 3 of 4). ProSeg 3.2.0 achieves lower MECR and hybrid rate in 4 of 4 at lower transcript recall and cytoplasm F1.

### Prior-release regression and full-slide scaling (16 CPU threads)

Earlier datasets (including the v0.1.0 and v0.2.0 holdouts, which are not blind to v0.3.0) plus full development slides are re-run below. Every tiled run converged cleanly (457 of 457 tiles total across all datasets, 0 NaNs). Membrane-only F1 is omitted for Prime mouse brain ROI where the membrane subset is degenerate (< 0.05 for all methods).

| Dataset | Tx | v0.2.0 Cyto F1 | v0.3.0 Cyto F1 | Voronoi 5 µm Cyto F1 | v0.3.0 Mem F1 / IoU | v0.3.0 MECR (Voronoi) | Time (s) | Tiles |
|---|---:|---:|---:|---:|---|---|---:|---:|
| CosMx lung FOV 1–3 | 3.38M | 0.605 | 0.663 | 0.675 | — / 0.812 | 0.0804 (0.0902) | 41.9 | 12/12 |
| Prime prostate ROI | 373k | 0.582 | 0.625 | 0.656 | 0.536 / 0.713 | 0.0078 (0.0091) | 3.8 | 1 |
| Prime prostate full | 53.3M | 0.580 | 0.636 | 0.650 | 0.507 / 0.741 | 0.0091 (0.0106) | 667.0 | 88/88 |
| Prime skin ROI | 1.74M | 0.716 | 0.728 | 0.736 | 0.510 / 0.728 | 0.0184 (0.0190) | 22.1 | 4/4 |
| Prime skin full | 63.1M | 0.665 | 0.710 | 0.719 | 0.506 / 0.743 | 0.0218 (0.0289) | 815.8 | 103/103 |
| CosMx lung FOV 15–17 | 3.30M | 0.448 | 0.537 | 0.622 | — / 0.696 | 0.0772 (0.0921) | 41.6 | 3/3 |
| Colon P2 ROI | 423k | 0.606 | 0.658 | 0.680 | — / 0.731 | 0.0636 (0.0704) | 3.9 | 1 |
| Colon P2 full | 50.6M | 0.643 | 0.671 | 0.677 | — / 0.750 | 0.0604 (0.0669) | 612.9 | 119/119 |
| Prime lung ROI | 321k | 0.665 | 0.709 | 0.733 | 0.442 / 0.782 | 0.0247 (0.0306) | 3.9 | 1 |
| Prime mouse brain ROI | 1.13M | 0.601 | 0.741 | 0.676 | — / 0.829 | 0.0604 (0.0800) | 9.2 | 1 |
| Pancreas full (dev) | 7.17M | 0.610 | 0.642 | 0.647 | — / 0.669 | 0.0359 (0.0377) | 105.2 | 18/18 |
| Mouse brain full (dev) | 9.45M | — | — | — | — / — | 0.0856 (0.1154) | 94.4 | 23/23 |
| Breast Rep1 full (dev) | 34.5M | — | — | — | — / — | 0.0604 (0.0696) | 365.2 | 80/80 |

On the 34.5M Breast Rep1 slide, Chromium-calibrated MECR O/E falls from 0.651 (10x default) and 0.509 (Voronoi 5 µm) to 0.452 in 365.2 s (up slightly from 0.432 in v0.2.0).

On the 344k Breast ROI, downstream MERIDIAN 2D embeddings show hybrid fraction 52.7% (1,984 cells, silhouette 0.100) versus 79.8% for 10x default (silhouette 0.108) and 48.1% for ProSeg 3.2.0 (silhouette 0.154).

### Empirical tempering tradeoff (v0.3.0 vs v0.2.0)

Version 0.3.0 introduces two empirical constants—half-power gene LLR tempering (0.5) and a local-background divisor of √e (replacing e)—alongside expression-gated local-contrast seeding. The table below lists both gains and measured tradeoffs against v0.2.0 and untempered (1.0) likelihoods.

| Metric | v0.2.0 | v0.3.0 (0.5, √e) | v0.3.0 (1.0) | Notes |
|---|---:|---:|---:|---|
| Synthetic S4 prior F1 / bg recall | 0.964 / 0.710 | 0.951 / 0.642 | 0.965 / 0.734 | 1.0 leads on conditionally i.i.d. synthetic truth |
| Synthetic S9 4× shift F1 / bg recall | 0.962 / 0.726 | 0.950 / 0.643 | 0.964 / 0.762 | 1.0 leads on conditionally i.i.d. synthetic truth |
| Breast ROI cyto F1 / MECR | 0.681 / 0.0265 | 0.687 / 0.0261 | 0.681 / 0.0266 | 0.5 ties 5 µm Voronoi (0.687) at lower MECR |
| Pancreas ROI cyto F1 / MECR | 0.586 / 0.0420 | 0.619 / 0.0426 | 0.599 / 0.0399 | 0.5 gains +2.0 pp stain F1; 1.0 has lower MECR |
| Breast Rep1 ROI cells / assigned / MECR | 2,329 / 0.715 / 0.0517 | 2,100 / 0.661 / 0.0567 | 2,086 / 0.692 / 0.0538 | Tradeoff vs v0.2.0 on unstained tissue |
| Mouse brain ROI cells / assigned / MECR | 2,436 / 0.749 / 0.0697 | 2,240 / 0.690 / 0.0748 | 2,198 / 0.761 / 0.0765 | Tradeoff vs v0.2.0 on unstained tissue |
| Packed 84% OOS recovery (of 20, 2 seeds) | 16, 16 | 13, 10 | 8, 8 | 0.5 improves packed nucleus-less recovery |
| Earlier held-out ROIs (mean of 4) | 0.580 | 0.661 | — | +8.1 pp mean (+14.0 pp on Prime mouse brain) |

![SEPTUM blind holdout, megascale, and downstream biology](figures/plate2_scale_blind_and_biology.png)

### Null calibration and stress tests

- **137 of 137 noise inputs = 0 cells:** 0 false cells across 3 homogeneous Poisson nulls, 7 inhomogeneous N = 40,000 nulls, 10 extended nulls (including 1×→4× sharp steps, sinusoidal stripes, checkerboard, Gaussian cloud + fake nuclei, and 1.4M Poisson), 4 optical re-detection nulls (up to 100% paired at d = 0.5), 20 depth-preserving and rising-depth Poisson redraws, 2D square lattices, a combined two-zone density step, and 90 small-N seeds. Baysor 0.9.0 (`-s 6.0`) assigns 99.98% (944 fake cells) on the 2D Poisson null; ProSeg requires prior segmentation.
- **Mixed tissue and synthetic morphology:** On 60 packed mixed-shape cells, SEPTUM scores macro F1 0.951 prior (vs Baysor 0.946, ProSeg 0.926, Voronoi 0.904) and 0.939 stain-free, with 3D stacked ARI 1.000, 4× shift ARI 0.962, and corrupted-prior ARI 0.912. Adjacent pure noise beside tissue assigns 0.0%–0.6% with prior and 0.6%–9.3% stain-free.
- **Controls and out-of-section cells:** Negative-control probes on breast are rejected 1.55× more often than real genes (4.9% vs 3.2%, down from 4.05× in v0.2.0 due to 0.5 tempering). Small prior cells (12–30 tx) recover 100% in dense tissue, rich 700–1,500-tx/cell prior cells recover F1 0.95–0.97, and out-of-section nucleus-less cells recover 18–20/20 down to 0.3×–0.5× density (27% coverage), 19–20/20 (46%–66%), and 10–15/20 (84% touching hex grids).

## Known limitations

- **Unstained ROI and specificity tradeoffs vs v0.2.0:** On breast Rep1 and mouse brain ROIs without membrane truth, v0.3.0 retains 5–6 pp fewer transcripts with slightly higher MECR and hybrid rate than v0.2.0 (see table above), and hybrid rate rose on 9 of 10 re-run earlier tissues alongside +4 to +14 pp higher cytoplasm F1.
- **Voronoi 5 µm on all-cell cytoplasm F1:** SEPTUM beats 5 µm Voronoi on 7 of 8 membrane-only F1 comparisons, 14 of 19 median IoU comparisons, 23 of 23 MECR comparisons, breast full FOV (0.677 vs 0.675), and Prime mouse brain (0.741 vs 0.676), while 5 µm Voronoi still edges all-cell cytoplasm F1 on CosMx and several confluent tissues by 0.2–8.5 pp (Prime ovary is a 0.679 tie).
- **Stain-free fallback:** Supply nuclear priors when DAPI is available. Stain-free cytoplasm F1 is 0.23–0.37 on real stained ROIs (1.2–3.6× over v0.2.0), tiny Visium HD crops assign 8.0% UMI, enclosed tissue-density noise pockets assign 85.7%–91.9% stain-free (2.1%–7.0% with prior), and rich uniform-disc cells (≥ 700 tx/cell) without nuclei can return 0 cells.
- **Cell-scale non-Poisson patterns and tiny panels:** Rotated period-20/40 stripes, hard on/off bands, 900 radius-5 holes, and thin filaments trigger the stain-free null (34%–69%), and tiny panels (G = 3–15) trigger ~10%–20% of Poisson seeds at ≤ 1.7% assigned. Binned-grid row order is exact stain-free and matched 35/36 with nuclei (worst-case 0.01% flip). Grids with > 20 entries per identical coordinate are out of scope.
- **Optional CUDA backend:** `cuda_backend.py` runs in FP64 via PyTorch-CUDA; CPU C++20/OpenMP is already faster at 16 threads (8.1 s vs 11.1 s on H100 at 1.04M transcripts using the identical `cuda_backend.py`), and `backend="auto"` selects CPU whenever compiled.

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants table.
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — Empirical 0.5×/2× constant-cliff perturbation audit of all `src/` constants.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
