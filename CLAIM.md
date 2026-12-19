# Claims, Contracts, and Trusted Base

This document states the software and numerical contracts of SEPTUM v0.1.0, separated into step-level safety (`OnCourse`) and completion correctness (`Exits`), together with its trusted computing base and explicit non-claims.

## OnCourse (Safety at Every Step)

These properties hold even if a run is interrupted, hits a memory limit, or encounters an I/O error:

- **Input immutability:** `segment()` never modifies caller-owned NumPy arrays in place.
- **No silent corruption:** Invalid inputs (non-finite coordinates or weights, negative gene or prior IDs, mismatched array lengths, non-positive weights, unsupported backend names, non-integer or `< 1` `n_threads`) raise `ValueError` before executing any solver state update.
- **Atomic file outputs:** CLI and serialization helpers (`save_anndata`, `save_geojson`) write to a sibling temporary path and perform an atomic `os.replace` so partial files are never left behind at the requested destination; existing symlinks at the target path are rejected with `ValueError`.
- **Bounded memory per tile:** Large inputs (`N > 1,500,000`, `backend != "reference"`) execute over deterministic core tiles plus a scale-derived halo so working memory stays bounded per tile rather than growing quadratically in molecule count.

## Exits (Correctness on Return)

- **CLI exit codes:** `0` indicates a complete, valid output bundle written atomically; `2` indicates malformed arguments, missing input files (checked before importing optional `pandas`/`pyarrow` dependencies), or invalid input data; `1` indicates an unexpected runtime or I/O error.
- **Output invariants:** On return from `segment()` with `N` molecules, `cell_id` is a 1D `int64` array of length `N` with non-negative entries (`0` denotes extracellular background, positive integers `1..C` denote segmented cells), `posterior` is a 1D finite `float64` array of length `N` within the closed interval `[0.0, 1.0]` representing the posterior probability of each entry's assigned label (or background `P0` when `cell_id == 0`, including across tile seams), and `diagnostics` contains only finite JSON-serializable scalars and strings. (Early returns on trivial `N < 3` or zero-span inputs return a compact diagnostics subset.)
- **Zero-tuning-knob signature:** The public `segment()` function exposes only data inputs (`x`, `y`, `gene_id`, optional `z`, `prior_cell_id`, `weights`), output metadata (`gene_names`, `compute_polygons`), and execution controls (`backend`, `n_threads`). It exposes no statistical tuning knobs or variadic escape hatches.
- **Determinism and symmetry:** On CPU, `n_threads=1` and `n_threads=k` produce bit-identical `cell_id` and `posterior` arrays. Output partitions are invariant to coordinate translation, positive isotropic coordinate rescaling, `SO(2)` rotation (exact below ~4,000 transcripts; above ~4,000 transcripts, strided probe subsets for `h_mode` and `w_z,sf` follow `x`-sorted canonical order, giving ARI ~0.94–0.97 on 283k real breast with 0.26% assigned/unassigned flips and 0.9997 on 14.8k synthetic), input row permutation (including binned duplicate-coordinate entries with equal-frequency genes, broken via relabel-invariant gene spatial moments), gene-ID relabeling, and positive prior-ID relabeling, and treat an all-zero `prior_cell_id` identically to `prior_cell_id=None`.
- **Twin-reference parity:** The compiled C++20 CPU backend (`backend="cpu"`) implements the same mathematical specification as the pure-Python/NumPy twin reference (`backend="reference"`), verified by differential tests. The optional FP64 CUDA backend (`backend="cuda"`) uses GPU `index_add_` reductions (which do not guarantee bitwise cross-run determinism across arbitrary GPU architectures) and is verified against CPU on real and synthetic datasets.

## Trusted Computing Base

Verification relies on:

- The Python interpreter, NumPy, SciPy, and (when used) PyArrow, pandas, AnnData, Shapely, and PyTorch/CUDA runtime and GPU driver.
- The host C++20 compiler (and optional OpenMP runtime) and operating-system filesystem/memory primitives.
- IEEE-754 floating-point arithmetic; abstract real-number derivations match compiled code up to finite-precision rounding tolerances.

## Explicit Non-Claims

- **Not strictly constant-free:** SEPTUM exposes zero user-facing tuning knobs, but retains fixed dimensionless internal constants (each documented and audited in `METHOD.md`).
- **Not a proof of biological ground truth:** Lower mutually exclusive co-expression rate or higher agreement with membrane stains indicates reduced boundary bleed and stronger concordance with paired staining, not recovery of physical membranes where transcripts are absent or completely overlapping in both space and expression.
- **Nucleus-anchored primary mode & conservative stain-free fallback:** SEPTUM v0.1.0 is primarily a nucleus-anchored segmenter with a conservative stain-free fallback. Its local inhomogeneous-Poisson null test (linearly detrended MAD variance of log `k`-NN radii plus `SO(2)`-aligned four-quadrant unbiased two-sample `MMD^2`) returns `0` false cells on homogeneous Poisson fields (2D/3D/fake-prior) and across smooth/flat inhomogeneous nulls (linear density ramp, `1x->50x` exponential ramp, Gaussian bump, pure Gaussian and heavy-tailed `t_3` clouds, flat disc, flat field with holes, flat 2-zone/checkerboard/gradient, and density ramp + random uniform fake nuclei), and `0.1–4.1%` assigned in pure Poisson noise regions beside real tissue. At sharp density discontinuities (`1x|4x` step, sinusoidal stripes, 10 broad lobes), `0.3–2.2%` of noise transcripts are assigned; extreme sub-cell pair-clumping (every transcript duplicated within `0.5` units) triggers `11–14%` assignment; and because prior concordance is estimated dataset-wide, fake nuclei injected either beside real tissue (`4.8%` noise assigned) or centered on random transcripts of a curved Gaussian cloud can yield nonzero prior trust. As an honest consequence of this strict local null control, stain-free mode recovers well-separated synthetic cells (`95.3%` foreground ARI) but behaves conservatively on confluent, density-flat real tissue with no nuclear prior (`2.9%` assigned on breast ROI, `20.3%` on pancreas ROI).
- **Dense binned assays (`> 20` genes per identical coordinate):** Unique-site aggregation normalizes scale and density on sparse binned assays (such as 2-micron Visium HD averaging 1–3 entries per bin). On much denser binned grids where more than `k_g = 20` entries share the exact same `(x, y)` coordinate, the 20-NN graph stays inside a single bin and downstream gene-homophily/KDE signals degenerate; coarse spot-level Visium (`55 µm`) is outside scope.
- **Raw image decoding and filtering:** SEPTUM accepts decoded coordinates as given and does not apply `qv` filtering or strip negative-control probes inside `load_transcripts()`; callers should filter low-quality or control codewords before calling `segment()` when desired.
- **OOM aborts:** While tiling bounds working memory per tile, an external OS out-of-memory kill can still terminate the process before completion; `OnCourse` ensures no half-written output replaces a target file.
