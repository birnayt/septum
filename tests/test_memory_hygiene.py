"""Regression tests for chunked kNN queries and bounded peak memory in SEPTUM."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from scipy.spatial import cKDTree

import septum
from septum import solver as _solver
from conftest import make_two_type_fixture


def test_query_knn_and_shell_rms_matches_full_query_and_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked kNN + scaled shell RMS matches full (N, k_b+1) query including extreme scales and ties."""
    rng = np.random.default_rng(101)
    pts = rng.normal(size=(157, 2))
    # Inject 6 coincident points (k_s + 1) to exercise zero-distance shell entries
    pts[10:16] = pts[10]

    assert np.array_equal(_solver._chunk_rms(np.zeros((3, 4), dtype=np.float64)), np.zeros(3))

    k_g, k_s, k_b = 20, 5, 40
    d_full, nn_full = cKDTree(pts).query(pts, k=k_b + 1, workers=1)
    r0 = float(np.median(d_full[:, 10]))
    ref_ys = np.log(np.maximum(np.mean((d_full[:, k_s // 2 + 1 : k_s + 1] / r0) ** 2, axis=1), 1e-12))
    ref_yb = np.log(np.maximum(np.mean((d_full[:, k_b // 2 + 1 : k_b + 1] / r0) ** 2, axis=1), 1e-12))

    monkeypatch.setattr(_solver, "_KNN_CHUNK", 37)
    d_out, nn_out, rms_s, rms_b = _solver._query_knn_and_shell_rms(pts, k_g, k_s, k_b, 2)
    ys = 2.0 * np.log(np.maximum(rms_s / r0, 1e-6))
    yb = 2.0 * np.log(np.maximum(rms_b / r0, 1e-6))

    assert np.array_equal(d_out, d_full[:, : k_g + 1])
    assert np.array_equal(nn_out, nn_full[:, : k_g + 1])
    assert np.allclose(ys, ref_ys, rtol=1e-12, atol=1e-12)
    assert np.allclose(yb, ref_yb, rtol=1e-12, atol=1e-12)

    # Extreme underflow scale (1e-160)^2 underflows to subnormal/zero without row scaling.
    # Test _chunk_rms directly at 1e-160 (avoiding SciPy cKDTree internal dx^2+dy^2 underflow).
    sc_tiny = 1e-160
    s_slice = d_full[:, k_s // 2 + 1 : k_s + 1]
    b_slice = d_full[:, k_b // 2 + 1 : k_b + 1]
    ys_tiny = 2.0 * np.log(np.maximum(_solver._chunk_rms(s_slice * sc_tiny) / (r0 * sc_tiny), 1e-6))
    yb_tiny = 2.0 * np.log(np.maximum(_solver._chunk_rms(b_slice * sc_tiny) / (r0 * sc_tiny), 1e-6))
    assert np.allclose(ys_tiny, ref_ys, rtol=1e-12, atol=1e-12)
    assert np.allclose(yb_tiny, ref_yb, rtol=1e-12, atol=1e-12)

    # Through cKDTree at 1e-100 (safe in cKDTree, still exact with chunked RMS)
    sc = 1e-100
    _, _, rms_s_c, rms_b_c = _solver._query_knn_and_shell_rms(pts * sc, k_g, k_s, k_b, 1)
    assert np.allclose(2.0 * np.log(np.maximum(rms_s_c / (r0 * sc), 1e-6)), ref_ys, rtol=1e-12, atol=1e-12)
    assert np.allclose(2.0 * np.log(np.maximum(rms_b_c / (r0 * sc), 1e-6)), ref_yb, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["2d_prior", "2d_sf", "3d_prior", "dup_xy"])
def test_chunked_paths_bit_exact_across_chunk_sizes(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Chunking kNN and initial candidate assembly leaves outputs bit-identical."""
    x, y, g, pr, _, _ = make_two_type_fixture(seed=73, n_cells=10, tx_per_cell=60, G=24)
    z = None
    if mode == "2d_sf":
        pr = None
    elif mode == "3d_prior":
        rng = np.random.default_rng(74)
        z = np.where(pr % 2 == 0, 2.0, 12.0) + rng.normal(0.0, 0.8, size=len(x))
    elif mode == "dup_xy":
        x = np.round(x / 1.0) * 1.0
        y = np.round(y / 1.0) * 1.0
        pr = None
        assert len(np.unique(np.column_stack([x, y]), axis=0)) < len(x)

    monkeypatch.setattr(_solver, "_KNN_CHUNK", 100_000)
    r_big = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend="cpu", n_threads=2)

    monkeypatch.setattr(_solver, "_KNN_CHUNK", 53)
    r_small = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend="cpu", n_threads=2)

    if mode == "3d_prior":
        assert r_small.diagnostics["dim"] == 3

    assert np.array_equal(r_big.cell_id, r_small.cell_id)
    assert np.array_equal(r_big.posterior, r_small.posterior)
    assert r_small.diagnostics["nan_count"] == 0


def test_peak_traced_memory_drops_without_full_knn_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Peak Python/NumPy traced memory avoids retaining full (N, 41) and (N, 64) kNN matrices."""
    if _solver._cpp_mod is None:
        pytest.skip("Compiled C++20 extension required for 40k-transcript memory benchmark")
    rng = np.random.default_rng(89)
    xs, ys, gs, prs = [], [], [], []
    cid = 1
    for r_i in range(20):
        for c_i in range(20):
            cx, cy = 12.0 + c_i * 18.0, 12.0 + r_i * 18.0
            rad = 5.0 * np.sqrt(rng.uniform(0.0, 1.0, 100))
            ang = rng.uniform(0.0, 2.0 * np.pi, 100)
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            ct = (r_i + c_i) % 4
            gs.append(rng.integers(ct * 8, (ct + 1) * 8, size=100, dtype=np.int32))
            prs.append(np.where(rad <= 2.6, cid, 0).astype(np.int64))
            cid += 1
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    pr = np.concatenate(prs)
    n = len(x)
    monkeypatch.setattr(_solver, "_KNN_CHUNK", 1024, raising=False)
    tracemalloc.start()
    try:
        r = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert r.n_cells >= 360
    # Unchunked v0.3.0 retains (N, 41) + (N, 21) + (N, 64) kNN matrices (~4,312 B/tx at N=40,000 vs ~1,695 B/tx).
    assert peak < 2_500 * n, f"peak traced memory too high: {peak / n:.1f} B/tx"
