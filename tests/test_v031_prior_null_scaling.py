"""Regression tests for SEPTUM v0.3.1: constant-density N-invariant prior-mode null calibration."""
from __future__ import annotations

import math
import random
import numpy as np
import pytest
from scipy.spatial import cKDTree

import septum
from septum import solver as sv


def _make_fake_prior(n: int, seed: int = 1001, radius: float = 4.0, weighted: bool = False):
    rng = np.random.default_rng(seed)
    side = 500.0 * math.sqrt(n / 40_000.0)
    x = rng.uniform(0.0, side, n)
    y = rng.uniform(0.0, side, n)
    g = rng.integers(0, 100, n, dtype=np.int32)
    n_nuc = round(200 * n / 40_000)
    cx = rng.uniform(20.0, side - 20.0, n_nuc)
    cy = rng.uniform(20.0, side - 20.0, n_nuc)
    d, ix = cKDTree(np.column_stack([cx, cy])).query(np.column_stack([x, y]), k=1)
    prior = np.where(d <= radius, ix + 1, 0).astype(np.int64)
    w = (1.0 + rng.poisson(2.0, n)).astype(np.float64) if weighted else None
    return x, y, g, prior, w


@pytest.mark.parametrize("n", [40_000, 200_000])
def test_fake_prior_constant_density_zero_cells_across_n(n: int) -> None:
    """Random 4 um fake nuclei on constant-density uniform noise return 0 cells at 40k and 200k."""
    x, y, g, prior, _ = _make_fake_prior(n, seed=1001)
    res = septum.segment(x, y, g, prior_cell_id=prior, n_threads=4)
    assert res.n_cells == 0
    assert res.assigned_fraction == 0.0


def test_weighted_fake_prior_null_zero_cells() -> None:
    """Weighted i.i.d. fake-prior null (w_i = 1 + Poisson(2)) stays calibrated at 0 cells."""
    x, y, g, prior, w = _make_fake_prior(40_000, seed=1002, weighted=True)
    res = septum.segment(x, y, g, prior_cell_id=prior, weights=w, n_threads=4)
    assert res.n_cells == 0


def test_kish_dm_weight_scale_invariance_and_underflow_safety() -> None:
    """Global and local Kish-weighted DM z-scores are invariant to positive weight scaling and safe at tiny weights."""
    rng = np.random.default_rng(7)
    n_pr, n_genes, n_tx = 80, 50, 1600
    prior = rng.integers(1, n_pr + 1, n_tx, dtype=np.int32)
    g = rng.integers(0, n_genes, n_tx, dtype=np.int32)
    w = (1.0 + rng.poisson(3.0, n_tx)).astype(np.float64)
    mx = rng.uniform(0.0, 100.0, n_pr)
    my = rng.uniform(0.0, 100.0, n_pr)
    idx = np.arange(n_pr, dtype=np.int64)

    z1, icc1 = sv._compute_prior_dm_significance(prior, g, w, n_pr, n_genes)
    z2, icc2 = sv._compute_prior_dm_significance(prior, g, 17.5 * w, n_pr, n_genes)
    assert math.isclose(z1, z2, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(icc1, icc2, rel_tol=1e-12, abs_tol=1e-12)

    zl1 = sv._compute_local_prior_dm_z(prior, g, w, mx, my, idx, n_pr, n_genes, 32, 2)
    zl2 = sv._compute_local_prior_dm_z(prior, g, 17.5 * w, mx, my, idx, n_pr, n_genes, 32, 2)
    np.testing.assert_allclose(zl1, zl2, rtol=1e-12, atol=1e-12)

    # Extreme underflowing weight must not raise sparsity mismatch or NaN
    w_tiny = np.full(n_tx, 1e-160, dtype=np.float64)
    zt = sv._compute_local_prior_dm_z(prior, g, w_tiny, mx, my, idx, n_pr, n_genes, 32, 2)
    assert np.all(np.isfinite(zt))


def test_half_tissue_half_fake_nuclei_rejects_noise_side() -> None:
    """Real structured cells with priors do not unlock fake nuclei placed in a distant uniform noise field."""
    rng = np.random.default_rng(19)
    # 20 real cells on [0, 80]^2 with 2 distinct gene programs
    xs, ys, gs, prs = [], [], [], []
    for c in range(20):
        cx, cy = 10.0 + (c % 5) * 16.0, 10.0 + (c // 5) * 16.0
        n_nuc = 35
        ang = rng.uniform(0.0, 2.0 * math.pi, n_nuc)
        rad = 3.0 * np.sqrt(rng.uniform(0.0, 1.0, n_nuc))
        xs.append(cx + rad * np.cos(ang))
        ys.append(cy + rad * np.sin(ang))
        gs.append(rng.integers(0 if c % 2 == 0 else 25, 25 if c % 2 == 0 else 50, n_nuc, dtype=np.int32))
        prs.append(np.full(n_nuc, c + 1, dtype=np.int64))
    xr, yr, gr, prr = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(prs)
    xn, yn, gn, prn, _ = _make_fake_prior(40_000, seed=21)
    xn = xn + 400.0
    gn = gn % 50
    prn = np.where(prn > 0, prn + 20, 0)
    res = septum.segment(
        np.concatenate([xr, xn]), np.concatenate([yr, yn]),
        np.concatenate([gr, gn]), prior_cell_id=np.concatenate([prr, prn]), n_threads=4,
    )
    assert int(np.sum(res.cell_id[len(xr):] > 0)) == 0
    assert len(np.unique(res.cell_id[:len(xr)][res.cell_id[:len(xr)] > 0])) >= 18


def test_five_seed_determinism_with_local_prior_dm() -> None:
    """Five distinct global RNG seeds yield bit-identical assignments when local prior DM runs."""
    x, y, g, prior, _ = _make_fake_prior(10_000, seed=31)
    ref = septum.segment(x, y, g, prior_cell_id=prior, n_threads=2).cell_id
    for sd in range(5):
        random.seed(sd)
        np.random.seed(sd)
        got = septum.segment(x, y, g, prior_cell_id=prior, n_threads=2).cell_id
        assert np.array_equal(got, ref)
