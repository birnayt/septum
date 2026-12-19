# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

It combines a deterministic C++20/OpenMP solver with optional nuclear or stain priors, a local inhomogeneous-Poisson noise model, and an optional FP64 CUDA backend. Every internal constant is dimensionless and documented in [METHOD.md](METHOD.md), with zero user-facing tuning knobs.

## Highlights

- **Zero tuning knobs:** Characteristic scale, axial anisotropy, prior concordance, cell-type rank, compartment shifts, and background rates are inferred directly from each dataset.
- **Fast and deterministic:** Segments 1.04 million transcripts in 10.0 s on 16 CPU threads (3.8× faster than Baysor 0.9.0 and 10.1× faster than ProSeg 3.2.0) with bit-identical output across thread counts (1t vs 16t max difference 0.0).
- **Local noise control:** Returns 0 false cells across 3 homogeneous Poisson nulls and 7 smooth or flat inhomogeneous nulls (ramps, Gaussian and heavy-tailed t₃ clouds, flat two-zone fields, smooth gradients, and ramps with random fake nuclei), and 0.1%–4.1% assigned in pure-noise regions placed beside real tissue.
- **Scales to full slides:** Haloed disjoint-core tiling runs automatically above 1.5 million transcripts with bounded memory, segmenting 63.1 million transcripts (5,006 genes) in 19.5 min on 16 CPU threads (20.2 GB peak RSS, including loading).
- **Standard outputs:** Exports per-transcript labels, posterior probabilities, AnnData count matrices (`.h5ad`), and optional GeoJSON cell polygons.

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
    z=z,                           # optional 3D coordinate
    gene_id=gene_id,               # non-negative integer gene indices
    prior_cell_id=nuclear_cell_id, # optional; 0 = unassigned, >0 = nucleus ID
    weights=umi_counts,            # optional; for sparse binned assays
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

The CLI auto-detects standard Xenium, CosMx, and MERFISH columns and writes `assignments.parquet`, `summary.json`, and optional `cells.h5ad` and `cell_polygons.geojson` atomically. Note that `load_transcripts` does not filter by quality score (`qv`) or drop negative-control probes automatically; filter decoded transcripts upstream when desired.

## How it works

SEPTUM treats segmentation as sparse log-domain unbalanced Optimal Transport with an unconstrained extracellular background sink. Full equations and the complete surviving-constants table live in [METHOD.md](METHOD.md).

1. **Scale and local null calibration:** Median-centers and normalizes coordinates by median 10-NN distance. At every local density maximum, a 400-neighbor ball computes a linearly detrended MAD-variance statistic and a rotation-aligned four-quadrant unbiased MMD² gene test to reject smooth spatial or transcriptional gradients without a single dataset-wide switch.
2. **Prior fusion and 3D scaling:** Evaluates prior concordance from both two-sided local nuclear density contrast and Cochran-Pearson Dirichlet-Multinomial overdispersion. Axial coordinates are scaled continuously by intraclass correlation so flat monolayers remain 2D while stacked layers separate in 3D.
3. **Affinity and unbalanced Sinkhorn EM:** Tracks 10 sparse candidate cells per transcript (refreshed along the k-NN graph for elongated and crescent shapes), combining Wiener-denoised density, product-of-experts surface and inverse-Wishart Mahalanobis terms, bounded mean-field Potts KDE coupling, and a Marchenko-Pastur hierarchical Empirical-Bayes gene model with nuclear/cytoplasmic shift and leave-one-out subtraction. Upper-KL column duals and Frank-Wolfe damping yield converged posteriors.

## Benchmarks

All CPU timings below were measured on the same x86_64 host with 16 CPU threads (GPU unused). GPU timings are explicitly tagged as NVIDIA H100 80GB HBM3. Machine-readable JSON files live in [benchmarks/](benchmarks/).

### Held-out stain agreement and specificity (development ROIs, 16 CPU threads)

All methods ran with identical nuclear priors and strict 1-to-many precision (unanchored cells predicted on true background do not count as true positives). `MECR` is the mean Jaccard mutually exclusive co-expression rate across lineage marker pairs (lower is better); `Hybrid` is the fraction of cells expressing two or more mutually exclusive lineages.

| Dataset | Method | Cells | Assigned | Cyto F1 | Membrane F1 | Median IoU | MECR | Hybrid | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Xenium breast (283k tx, 1,839 nuclei) | 10x stain ref | 1,939 | 0.919 | — | — | 1.000 | 0.0244 | 0.227 | — |
| | Voronoi 5 µm | 1,839 | 0.987 | 0.687 | — | 0.743 | 0.0282 | 0.263 | 0.07 |
| | SEPTUM | 1,838 | 0.977 | 0.675 | — | 0.736 | 0.0271 | 0.231 | 2.70 |
| | ProSeg 3.2.0 | 1,839 | 0.825 | 0.471 | — | 0.440 | 0.0281 | 0.132 | 38.78 |
| | ProSeg 3.2.0 (no diff.) | 1,839 | 0.721 | 0.503 | — | 0.512 | 0.0248 | 0.104 | 32.86 |
| | Baysor 0.9.0 (conf 0.8) | 2,251 | 0.996 | 0.482 | — | 0.597 | 0.0217 | 0.219 | 8.73 |
| Xenium ovary (174k tx, 622 nuclei) | 10x stain ref | 623 | 0.906 | — | — | 1.000 | 0.0874 | 0.730 | — |
| | Voronoi 5 µm | 622 | 0.984 | 0.766 | 0.460 | 0.810 | 0.0947 | 0.767 | 0.04 |
| | SEPTUM | 630 | 0.919 | 0.720 | 0.486 | 0.772 | 0.0738 | 0.646 | 2.85 |
| | ProSeg 3.2.0 | 622 | 0.784 | 0.487 | 0.327 | 0.415 | 0.0837 | 0.481 | 25.12 |
| | ProSeg 3.2.0 (no diff.) | 622 | 0.716 | 0.555 | 0.382 | 0.531 | 0.0692 | 0.297 | 16.83 |
| | Baysor 0.9.0 (conf 0.8) | 1,125 | 0.997 | 0.462 | 0.305 | 0.636 | 0.0563 | 0.504 | 5.26 |
| Xenium pancreas (266k tx, 5,045 nuclei) | 10x stain ref | 5,338 | 0.770 | — | — | 1.000 | 0.0376 | 0.600 | — |
| | Voronoi 5 µm | 5,045 | 0.893 | 0.627 | — | 0.650 | 0.0446 | 0.656 | 0.04 |
| | SEPTUM | 5,054 | 0.893 | 0.599 | — | 0.625 | 0.0401 | 0.601 | 4.89 |
| | ProSeg 3.2.0 | 5,042 | 0.815 | 0.461 | — | 0.390 | 0.0277 | 0.528 | 57.44 |
| | Baysor 0.9.0 (conf 0.8) | 6,143 | 0.986 | 0.465 | — | 0.538 | 0.0400 | 0.524 | 10.33 |

On the 1.04M-transcript Xenium breast full FOV (7,011 nuclei), SEPTUM ran in 10.0 s on 16 CPU threads (Cyto F1 0.660, IoU 0.723, Hybrid 0.263), compared with 37.8 s for Baysor 0.9.0 conf 0.8 (Cyto F1 0.459, 10,592 cells) and 100.9 s for ProSeg 3.2.0 (Cyto F1 0.498).

On the same 1.04M dataset, SEPTUM's optional FP64 CUDA backend (NVIDIA H100 80GB) ran in 15.2 s (3,161 MB peak VRAM) with identical `cell_id` labels and max posterior difference 6.61e-08 versus CPU; because PCIe transfers exceed the C++20 loop cost, `backend="auto"` selects CPU when the extension is compiled.

### Sealed blind holdout and full-slide scaling (16 CPU threads)

Locked SEPTUM v0.1.0 was evaluated once on untouched held-out tissues spanning two platforms (NanoString CosMx SMI at 0.18 µm/px verified from FOV positions, and 5,006-gene Xenium Prime 3.0), alongside three full-slide development tissues (171.9M unique transcripts total; 327 of 328 tiled runs converged with 0 NaNs).

| Dataset (split) | Transcripts | Method | Assigned | Cyto F1 | Membrane F1 | Median IoU | MECR | Hybrid | Time (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx Lung FOV 1–3 (blind) | 3.38M | Platform ref | 0.825 | — | — | 1.000 | 0.0806 | 0.659 | — |
| | | Voronoi 5 µm | 0.870 | 0.675 | — | 0.800 | 0.0902 | 0.731 | 0.7 |
| | | SEPTUM | 0.867 | 0.612 | — | 0.800 | 0.0694 | 0.570 | 56.6 |
| | | ProSeg 3.2.0 | 0.858 | 0.494 | — | 0.522 | 0.0740 | 0.581 | 171.7 |
| Xenium Prime Prostate ROI (blind) | 373k | Voronoi 5 µm | 0.843 | 0.656 | 0.557 | 0.688 | 0.0091 | 0.005 | 0.1 |
| | | SEPTUM | 0.811 | 0.565 | 0.482 | 0.702 | 0.0095 | 0.003 | 5.2 |
| | | ProSeg 3.2.0 | 0.643 | 0.453 | 0.392 | 0.351 | 0.0086 | 0.003 | 58.3 |
| Xenium Prime Prostate full (blind) | 53.3M | Voronoi 5 µm | 0.847 | 0.650 | 0.507 | 0.695 | 0.0106 | 0.008 | 11.6 |
| | | SEPTUM | 0.788 | 0.571 | 0.452 | 0.729 | 0.0084 | 0.004 | 850.2 |
| Xenium Prime Skin ROI (blind) | 1.74M | Voronoi 5 µm | 0.951 | 0.736 | 0.434 | 0.715 | 0.0190 | 0.036 | 0.3 |
| | | SEPTUM | 0.564 | 0.464 | 0.424 | 0.583 | 0.0233 | 0.017 | 32.8 |
| | | ProSeg 3.2.0 | 0.841 | 0.564 | 0.327 | 0.456 | 0.0304 | 0.027 | 114.9 |
| Xenium Prime Skin full (blind) | 63.1M | Voronoi 5 µm | 0.920 | 0.719 | 0.468 | 0.718 | 0.0289 | 0.131 | 13.7 |
| | | SEPTUM | 0.633 | 0.503 | 0.396 | 0.642 | 0.0156 | 0.048 | 1171.7 |
| Xenium Pancreas full (dev) | 7.17M | SEPTUM | 0.889 | 0.618 | — | 0.651 | 0.0345 | 0.403 | 146.6 |
| Xenium Mouse Brain full (dev) | 9.45M | SEPTUM | 0.768 | — | — | — | 0.0678 | 0.459 | 130.7 |
| Xenium Breast Rep1 full (dev) | 34.5M | SEPTUM | 0.792 | — | — | — | 0.0517 | 0.431 | 477.7 |

On the 34.5M-transcript Xenium Breast Rep1 slide, SEPTUM lowers dropout-invariant Chromium-calibrated MECR O/E from 0.651 (10x default) and 0.509 (Voronoi 5 µm) to 0.456, and hybrid rate from 0.704 to 0.431.

On the 344k Breast ROI, downstream MERIDIAN 2D embeddings cut hybrid rate from 79.8% (10x default, silhouette 0.108) to 39.4% (SEPTUM, silhouette 0.124), compared with 48.1% for ProSeg 3.2.0 (silhouette 0.154).

![SEPTUM megascale, blind holdout, and downstream biology](figures/plate2_scale_blind_and_biology.png)

### Null calibration and synthetic stress tests

- **Homogeneous Poisson nulls (2D, 3D, and 2D with random fake nuclei):** SEPTUM assigns 0.0% (0 cells) on all three, plus 0/90 false-cell runs across 30 seeds each at N = 300, 1,000, and 5,000 (G = 50). Baysor 0.9.0 (`-s 6.0`) assigns 99.98% (944 fake cells) on the 2D null; ProSeg requires prior segmentation.
- **Inhomogeneous nulls (N = 40,000):** SEPTUM assigns 0.0% (0 cells) on a 1×→6× linear ramp, Gaussian bump on flat floor, pure Gaussian cloud, heavy-tailed t₃ cloud, flat two-zone field, flat smooth gene gradient, and linear ramp with random fake nuclei.
- **Mixed tissue and morphology:** On 60 packed synthetic cells (round, 4.5:1 elongated, crescent), SEPTUM scores macro F1 0.957 with priors (vs Baysor 0.946, ProSeg 0.926, Voronoi 0.904) and 0.945 stain-free (vs Baysor 0.933 at `-s 6.0`), stays at F1 0.919–0.957 across partial-prior coverage (0–60 of 60 nuclei), and assigns only 0.1%–4.1% of transcripts in adjacent pure-noise fields.
- **Real negative controls and shuffled genes:** On Xenium breast, SEPTUM leaves negative-control probes unassigned 2.44× more often than real genes (5.56% vs 2.28%). On gene-shuffled Xenium breast, MECR O/E stays at 1.319 with spatial coherence 0.918 (no speckle cherry-picking).

## Known limitations

- **Nucleus-anchored primary mode:** Because the local null gate is strict on smooth fields, stain-free mode behaves conservatively on confluent, density-flat real tissue without nuclei (2.2%–45.9% assigned across the five real development ROIs, and 11.8% UMI assigned on a tiny Visium HD patch). Supply nuclear priors whenever DAPI is available.
- **Ultra-dense 5,000-gene tissue (Xenium Prime Skin):** At roughly 900 transcripts per cell, the 400-neighbor local-null ball sits inside half a keratinocyte, reducing retention (56.4% ROI, 63.3% full) and overall cytoplasm F1 (0.464 vs ProSeg 0.564 and Voronoi 0.736 on ROI), even though membrane-only F1 (0.424 vs 0.327), median IoU (0.583 vs 0.456), and MECR (0.0233 vs 0.0304) still beat ProSeg.
- **Voronoi 5 µm on all-cell cytoplasm F1:** Simple 5 µm expansion scores higher all-cell cytoplasm F1 on confluent breast, ovary, pancreas, CosMx, and prostate (because many reference cells are expanded or interior-stained near nuclei), while SEPTUM leads on membrane-only ovary and prostate IoU and lowers MECR and hybrid rates.
- **Unanchored cell counts:** On thin sections with abundant anucleate cytoplasm (such as breast Rep1 and mouse brain), SEPTUM seeds small anucleate pockets (2,948 cells from 1,815 nuclei on breast Rep1 ROI; 233,335 from 165,495 full), which lowers hybrid rates relative to nucleus-count-preserving methods.
- **Rotation invariance above 4,000 transcripts:** Translation, scale, row permutation (including equal-frequency binned coordinates), and gene relabeling are exact at all sizes. Rotation invariance is exact below 4,000 transcripts and approximate above 4,000 (37° ARI 0.941 prior / 0.970 stain-free on 283k breast, 0.26% assigned/unassigned flips) because strided probe subsets follow `x`-sorted order.
- **Sharp discontinuities and dense bins:** Sharp density discontinuities (1×|4× step, stripes, broad lobes) assign 0.3%–2.2%, extreme sub-cell pair-clumping (all transcripts duplicated within 0.5 units) assigns 11%–14%, and binned grids with more than 20 entries per identical `(x, y)` coordinate (such as coarse 55 µm Visium spots) are out of scope.
- **Convergence cap:** Across all 7 full-slide/FOV tiled runs, 327 of 328 tiles converged below flip fraction 0.001 (1 tile on 63.1M Skin hit the 40-iteration cap), as did the stain-free mouse brain ROI (final flip 0.0016).

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants audit.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
