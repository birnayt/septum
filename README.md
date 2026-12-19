# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH, and sparse 2 µm binned Visium HD).

Version 0.2.0 combines a deterministic C++20/OpenMP solver with optional nuclear or stain priors, a cell-density-adaptive local noise model, and an optional FP64 CUDA backend. Every internal constant is dimensionless and documented in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md), with zero user-facing tuning knobs.

## Highlights

- **Zero tuning knobs:** Characteristic scale, axial anisotropy, local-null window size, prior concordance, cell-type rank, compartment shifts, and background rates are inferred directly from each dataset.
- **Fast, deterministic, and rotation-invariant:** Segments 1.04 million transcripts in 9.3 s on 16 CPU threads (4.0× faster than Baysor 0.9.0 and 10.8× faster than ProSeg 3.2.0), with bit-identical output across thread counts (1t vs 16t max difference 0.0) and 37° rotation ARI 1.00000 on 283,358 real breast transcripts.
- **Local noise control:** Returns 0 false cells across 18 of 20 tested noise inputs (3 homogeneous Poisson, 7 smooth or flat inhomogeneous, and 8 extreme inputs including 1.4M-transcript Poisson and curved Gaussian clouds with random-transcript-centered fake nuclei), plus 0/90 seeds on small-N nulls (N = 300, 1,000, 5,000; G = 50).
- **Scales to full slides with 100% convergence:** Haloed disjoint-core tiling runs automatically above 1.5 million transcripts, completing 227.4 million unique real transcripts (231M counting regions alongside parent slides) across 12 datasets with 450 of 450 tiled runs converged and 0 NaNs (up to 63.1M transcripts in 16.4 min; up to 29.9 GB RSS on a stopped 149.4M-transcript lung slide).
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

The CLI auto-detects standard Xenium, CosMx, and MERFISH columns and writes `assignments.parquet`, `summary.json`, and optional `cells.h5ad` and `cell_polygons.geojson` atomically. Note that `load_transcripts` does not filter by quality score (`qv`) or drop negative-control probes automatically; filter decoded transcripts upstream when desired.

## How it works

SEPTUM treats segmentation as sparse log-domain unbalanced Optimal Transport with an unconstrained extracellular background sink. Full equations live in [METHOD.md](METHOD.md).

1. **Adaptive local null calibration:** Normalizes coordinates by median 10-NN distance and sets a local-null window spanning roughly three cells (400 to 4,000 transcripts via centroid-centered radial-rank thinning). At each evaluated local density maximum, it combines an isotropy-weighted linearly detrended MAD-variance test, a four-quadrant unbiased MMD² gene test, and regional-median Stouffer pooling without a single dataset-wide homogeneity switch.
2. **Paired prior fusion and 3D scaling:** Evaluates prior concordance from paired per-nucleus outer-annulus density contrast and Cochran-Pearson Dirichlet-Multinomial overdispersion, measuring peak coverage within the physical 2D nuclear radius. Axial coordinates are scaled continuously by intraclass correlation so flat monolayers remain 2D while stacked layers separate in 3D.
3. **Unanchored seeding and Sinkhorn EM:** Shifts unanchored peak thresholds smoothly toward the perinuclear cytoplasmic-annulus density as prior trust rises, protecting prior-anchored cells with an explicit base floor. Tracks 10 sparse candidate cells per transcript with adaptive oscillation-aware damping (safety ceiling 250 iterations) until flip fraction drops below 0.001.

## Benchmarks

All CPU timings below were measured on the same x86_64 host with 16 CPU threads (GPU unused). GPU timings are explicitly tagged as NVIDIA H100 80GB HBM3. Machine-readable JSON files live in [benchmarks/](benchmarks/).

### Development regions: held-out stain agreement and specificity (16 CPU threads)

All prior-assisted methods ran with identical nuclear priors and strict 1-to-many precision (unanchored cells predicted on true background do not count as true positives). `MECR` is the mean Jaccard mutually exclusive co-expression rate across lineage marker pairs (lower is better); `Hybrid` is the fraction of cells expressing two or more mutually exclusive lineages.

| Dataset | Method | Cells | Assigned | Cyto F1 | Membrane F1 | Median IoU | MECR | Hybrid | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Xenium breast (283k tx, 1,839 nuclei) | 10x stain ref | 1,939 | 0.919 | — | — | 1.000 | 0.0244 | 0.227 | — |
| | Voronoi 5 µm | 1,839 | 0.987 | 0.687 | — | 0.743 | 0.0282 | 0.263 | 0.07 |
| | SEPTUM | 1,835 | 0.981 | 0.681 | — | 0.739 | 0.0265 | 0.226 | 2.43 |
| | ProSeg 3.2.0 | 1,839 | 0.825 | 0.471 | — | 0.440 | 0.0281 | 0.132 | 38.78 |
| | ProSeg 3.2.0 (no diff.) | 1,839 | 0.721 | 0.503 | — | 0.512 | 0.0248 | 0.104 | 32.86 |
| | Baysor 0.9.0 (conf 0.8) | 2,251 | 0.996 | 0.482 | — | 0.597 | 0.0217 | 0.219 | 8.73 |
| Xenium ovary (174k tx, 622 nuclei) | 10x stain ref | 623 | 0.906 | — | — | 1.000 | 0.0874 | 0.730 | — |
| | Voronoi 5 µm | 622 | 0.984 | 0.766 | 0.460 | 0.810 | 0.0947 | 0.767 | 0.04 |
| | SEPTUM | 627 | 0.940 | 0.737 | 0.489 | 0.785 | 0.0773 | 0.687 | 2.03 |
| | ProSeg 3.2.0 | 622 | 0.784 | 0.487 | 0.327 | 0.415 | 0.0837 | 0.481 | 25.12 |
| | ProSeg 3.2.0 (no diff.) | 622 | 0.716 | 0.555 | 0.382 | 0.531 | 0.0692 | 0.297 | 16.83 |
| | Baysor 0.9.0 (conf 0.8) | 1,125 | 0.997 | 0.462 | 0.305 | 0.636 | 0.0563 | 0.504 | 5.26 |
| Xenium pancreas (266k tx, 5,045 nuclei) | 10x stain ref | 5,338 | 0.770 | — | — | 1.000 | 0.0376 | 0.600 | — |
| | Voronoi 5 µm | 5,045 | 0.893 | 0.627 | — | 0.650 | 0.0446 | 0.656 | 0.04 |
| | SEPTUM | 5,058 | 0.910 | 0.586 | — | 0.621 | 0.0420 | 0.619 | 4.05 |
| | ProSeg 3.2.0 | 5,042 | 0.815 | 0.461 | — | 0.390 | 0.0277 | 0.528 | 57.44 |
| | Baysor 0.9.0 (conf 0.8) | 6,143 | 0.986 | 0.465 | — | 0.538 | 0.0400 | 0.524 | 10.33 |

On the 1.04M-transcript Xenium breast full FOV (7,011 nuclei), SEPTUM ran in 9.3 s on 16 CPU threads (Cyto F1 0.665, IoU 0.727, MECR 0.0421, Hybrid 0.287), versus 37.8 s for Baysor 0.9.0 conf 0.8 (Cyto F1 0.459, 10,592 cells) and 100.9 s for ProSeg 3.2.0 (Cyto F1 0.498).

On the same 1.04M dataset, SEPTUM's optional FP64 CUDA backend (NVIDIA H100 80GB) ran in 11.9 s; `backend="auto"` selects CPU when the C++20 extension is compiled.

Without nuclei (stain-free mode), SEPTUM assigns 12.3% on breast ROI (Cyto F1 0.141), 5.8% on ovary (Cyto F1 0.064), 34.8% on breast Rep1 ROI, 74.1% on pancreas ROI (Cyto F1 0.303), 74.0% on mouse brain ROI, and 36.0% UMI fraction on a tiny 2 µm Visium HD patch (all converged).

### New untouched blind holdout (16 CPU threads)

Locked SEPTUM v0.2.0 was evaluated once on four newly downloaded untouched tissues (CosMx FOV 15–17 at 0.18 µm/px, Xenium Colon P2, and 5,000-gene Xenium Prime Lung and Mouse Brain, the latter at 1,659 transcripts/nucleus). All runs converged cleanly with 0 NaNs.

| Dataset | Tx (Genes) | Method | Cells | Assigned | Cyto F1 | Median IoU | MECR | Hybrid | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung FOV 15–17 | 3.30M (960) | Platform ref | 9,561 | 0.713 | — | 1.000 | 0.0787 | 0.598 | — |
| | | Voronoi 5 µm | 8,760 | 0.793 | 0.622 | 0.720 | 0.0921 | 0.663 | 0.7 |
| | | SEPTUM | 12,394 | 0.902 | 0.448 | 0.679 | 0.0634 | 0.519 | 50.7 |
| | | ProSeg 3.2.0 | 8,636 | 0.802 | 0.388 | 0.399 | 0.0738 | 0.534 | 167.6 |
| Xenium Colon P2 ROI | 423k (422) | Voronoi 5 µm | 2,490 | 0.823 | 0.680 | 0.737 | 0.0704 | 0.264 | 0.1 |
| | | SEPTUM | 2,644 | 0.800 | 0.606 | 0.683 | 0.0592 | 0.210 | 4.5 |
| | | ProSeg 3.2.0 | 2,484 | 0.638 | 0.430 | 0.353 | 0.0485 | 0.187 | 38.5 |
| | | Baysor 0.9.0 | 5,381 | 0.991 | 0.335 | 0.604 | 0.0415 | 0.097 | 10.5 |
| Xenium Colon P2 full | 50.6M (422) | Platform ref | 339,681 | 0.832 | — | 1.000 | 0.0582 | 0.126 | — |
| | | Voronoi 5 µm | 324,580 | 0.897 | 0.677 | 0.744 | 0.0669 | 0.160 | 10.7 |
| | | SEPTUM | 336,628 | 0.874 | 0.643 | 0.718 | 0.0582 | 0.131 | 680.4 |
| Xenium Prime Lung ROI | 321k (5,001) | Voronoi 5 µm | 1,100 | 0.907 | 0.733 | 0.762 | 0.0306 | 0.117 | 0.1 |
| | | SEPTUM | 1,314 | 0.869 | 0.665 | 0.768 | 0.0213 | 0.082 | 4.4 |
| | | ProSeg 3.2.0 | 1,095 | 0.698 | 0.519 | 0.412 | 0.0193 | 0.077 | 63.1 |
| | | Baysor 0.9.0 | 5,198 | 0.972 | 0.308 | 0.635 | 0.0098 | 0.008 | 8.5 |
| Xenium Prime Brain ROI | 1.13M (4,876) | Voronoi 5 µm | 683 | 0.730 | 0.676 | 0.725 | 0.0800 | 0.531 | 0.2 |
| | | SEPTUM | 1,323 | 0.742 | 0.601 | 0.812 | 0.0418 | 0.181 | 12.2 |
| | | ProSeg 3.2.0 | 683 | 0.641 | 0.582 | 0.567 | 0.0456 | 0.249 | 75.5 |
| | | Baysor 0.9.0 | 6,193 | 0.952 | 0.276 | 0.753 | 0.0250 | 0.036 | 29.6 |

On Prime Lung ROI, SEPTUM beats ProSeg 3.2.0 on membrane-only F1 (0.404 vs 0.266) and beats all incumbents on median IoU (0.768) while running 14.3× faster than ProSeg. On Prime Lung full (149.4M transcripts, 5,001 genes), the run reached 29.9 GB peak RSS and was stopped by a 3,600 s wall-time cap after Colon P2 50.6M finished.

### Prior-release regression and full-slide scaling (16 CPU threads)

The v0.1.0 holdout datasets are tracked separately in `benchmarks/summary_v010_regression.json` (plus full development slides in `summary_dev_and_scale.json`). Physical-radius `f_cov` fixed the dense 5,006-gene Skin retention drop, and every single tiled run converged (450 of 450 tiles total across all datasets).

| Dataset | Tx | SEPTUM v0.1.0 Cyto F1 | SEPTUM v0.2.0 Cyto F1 | Voronoi 5 µm Cyto F1 | v0.2.0 Mem F1 / IoU | v0.2.0 Time (s) | Tiles |
|---|---:|---:|---:|---:|---|---:|---:|
| CosMx lung FOV 1–3 | 3.38M | 0.612 | 0.605 | 0.675 | — / 0.790 | 47.7 | 12/12 |
| Prime Prostate ROI | 373k | 0.565 | 0.582 | 0.656 | 0.487 / 0.706 | 4.5 | 1 |
| Prime Prostate full | 53.3M | 0.571 | 0.580 | 0.650 | 0.445 / 0.730 | 746.7 | 88/88 |
| Prime Skin ROI | 1.74M | 0.464 | 0.716 | 0.736 | 0.461 / 0.725 | 25.4 | 4/4 |
| Prime Skin full | 63.1M | 0.503 | 0.665 | 0.719 | 0.444 / 0.730 | 983.0 | 103/103 |
| Pancreas full (dev) | 7.17M | 0.618 | 0.610 | 0.647 | — / 0.642 | 120.4 | 18/18 |
| Mouse brain full (dev) | 9.45M | — | — | — | — / — | 110.9 | 23/23 |
| Breast Rep1 full (dev) | 34.5M | — | — | — | — / — | 405.5 | 80/80 |

On the 34.5M Breast Rep1 slide, Chromium-calibrated MECR O/E falls from 0.651 (10x default) and 0.509 (Voronoi 5 µm) to 0.432 (v0.2.0).

On the two unstained ROIs, v0.2.0 trades slightly lower retention and higher MECR/hybrid rate against v0.1.0 for tighter noise control, dense-panel accuracy, and convergence.

Breast Rep1 ROI moves from 2,948 to 2,329 cells (0.728 to 0.715 assigned, MECR 0.0495 to 0.0517, hybrid 0.346 to 0.427); Mouse Brain ROI moves from 3,337 to 2,436 cells (0.763 to 0.749, MECR 0.0607 to 0.0697, hybrid 0.371 to 0.469).

On the 344k Breast ROI, downstream MERIDIAN 2D embeddings cut hybrid fraction from 79.8% (10x default, silhouette 0.108) to 43.9% (SEPTUM v0.2.0, silhouette 0.130), compared with 48.1% for ProSeg 3.2.0 (silhouette 0.154).

![SEPTUM blind holdout, megascale, and downstream biology](figures/plate2_scale_blind_and_biology.png)

### Null calibration and stress tests

- **Homogeneous, smooth, and extreme nulls (18 of 20 = 0 cells):** 0.0% assigned on 2D/3D/fake-prior Poisson, 7 inhomogeneous N = 40,000 nulls (1×→6× ramp, Gaussian bump, pure Gaussian, heavy-tailed t₃, flat two-zone, smooth gradient, ramp + fake nuclei), and 8 extended nulls (1×→50× exponential ramp, flat disc, 25 holes, 50-unit checkerboard, G = 8, G = 5,000, curved Gaussian cloud with random-transcript-centered fake nuclei, and 1.4M-transcript Poisson), plus 0/90 seeds at N = 300, 1,000, and 5,000 (G = 50). Baysor 0.9.0 (`-s 6.0`) assigns 99.98% (944 fake cells) on the 2D Poisson null; ProSeg requires prior segmentation.
- **Mixed tissue and synthetic morphology:** On 60 packed mixed-shape cells, SEPTUM scores macro F1 0.964 prior (vs Baysor 0.946, ProSeg 0.926, Voronoi 0.904) and 0.952 stain-free, with 3D stacked ARI 1.000 and 4× compartment-shift ARI 0.972. Adjacent pure-noise regions beside tissue assign 0.0%–0.2% with prior (0–2 false cells) and 0.1%–3.4% stain-free.
- **Negative controls and small/out-of-section cells:** Negative-control probes on breast are rejected 4.05× more often than real genes (8.02% vs 1.98%). Small prior-anchored cells (12–30 transcripts) recover 100% inside dense tissue (400–1,200 transcripts/cell), and out-of-section cytoplasm-only cells recover 20/20 across 1.0×–5.5× nuclear-density enrichment when their own areal density matches perinuclear cytoplasm.

## Known limitations

- **Voronoi 5 µm on all-cell cytoplasm F1:** Because SEPTUM retains unanchored cytoplasmic pockets and many reference cells are expanded or interior-stained, simple 5 µm Voronoi still leads on all-cell cytoplasm F1 by roughly 0.6–7 pp across stained ROIs (and wider on sparse CosMx FOV 15–17). SEPTUM leads on pure membrane-only F1 in ovary and skin ROI (0.461 vs 0.434; full skin 0.444 vs 0.468), beats ProSeg and Baysor on cytoplasm F1 everywhere, leads IoU on prostate, skin, Prime lung, and Prime brain, and cuts MECR and hybrids.
- **Sparse unanchored cells:** With trusted nuclei, out-of-section cytoplasm-only cells sparser than roughly 0.7× perinuclear cytoplasm fall below the cytoplasmic-annulus threshold (14–15/20 at 0.7×, 0/20 at 0.5× or 0.35× under 2.3× nuclear density; stain-free recovers 20/20 across all four).
- **Stain-free accuracy on confluent tissue:** Supply nuclear priors whenever DAPI is available; stain-free mode lifts assigned fraction over v0.1.0 (6%–74% across real ROIs) but still shows modest cytoplasm F1 (0.06–0.30) on real stained tissues.
- **Unanchored cell counts:** On tissues with abundant anucleate cytoplasm or neuropil (e.g., Prime mouse brain ROI: 1,323 cells from 683 nuclei; CosMx FOV 15–17: 12,394 from 8,760), unanchored pockets lower raw hybrid rates relative to nucleus-count-preserving methods.
- **Discontinuities, re-detections, and dense bins:** Sharp density steps (1×→4×) and sinusoidal stripes assign 2.1% and 1.4% (up to ~6.4% on alternate seeds); enclosed noise pockets inside tissue assign 0.9%–2.0% with prior and 46%–54% stain-free; sub-cell optical re-detection assigns 0% at ≤ 5%, 6%–8% at 20% random-gene, 14%–22% at 10%–20% same-gene, and 32% when 100% paired (deduplicate optical duplicates upstream); grids with > 20 entries per identical coordinate are out of scope.
- **Wall-time on 150M-transcript slides:** Full-slide throughput is ~0.06–0.09M transcripts/s on 16 CPU threads (a 149.4M Prime lung slide needs roughly 35–45 min).

## Documentation

- [METHOD.md](METHOD.md) — Complete 1-to-1 mathematical specification and surviving-constants table.
- [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) — Empirical 0.5×/2× constant-cliff perturbation audit of all `src/` constants.
- [CLAIM.md](CLAIM.md) — Input/output contracts, determinism guarantees, trusted base, and explicit non-claims.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License and citation

Licensed under the [Apache-2.0](LICENSE) license. See [CITATION.cff](CITATION.cff) for citation metadata.
