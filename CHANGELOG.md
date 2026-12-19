# Changelog

All notable changes to SEPTUM are documented in this file.

## 0.1.0 - 2026-12-19

- Initial release of SEPTUM, a zero-tuning-knob Bayesian spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics.
- Supports nucleus-anchored segmentation with a conservative local-null-calibrated stain-free segmentation and optional nuclear/membrane prior fusion with empirically self-calibrated prior strength.
- Includes optional per-entry count weights for binned assays such as Visium HD.
- Provides a readable reference implementation, a deterministic C++20 CPU backend (with optional guarded OpenMP for macOS compatibility), and an optional CUDA backend.
- Outputs per-transcript cell assignments, posterior assignment probabilities, diagnostics, optional AnnData count matrices, and optional GeoJSON cell boundary polygons.
