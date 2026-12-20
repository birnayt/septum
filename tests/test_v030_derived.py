"""Regression tests for SEPTUM v0.3.0 derived core, N-invariant duplicates, wide panels, and packaging."""
from __future__ import annotations

import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest

import septum
from septum import solver as _solver


@pytest.mark.parametrize("n_tx", [20_000, 100_000])
@pytest.mark.parametrize("sigma_d", [0.0, 0.3, 1.5])
def test_optical_duplicates_do_not_grow_with_n(n_tx: int, sigma_d: float) -> None:
    """10% same-gene duplicate detections return 0 cells regardless of dataset size N."""
    rng = np.random.default_rng(17)
    side = np.sqrt(n_tx * 2.0)
    n0 = int(round(n_tx / 1.1))
    nd = n_tx - n0
    x = rng.uniform(0.0, side, n0)
    y = rng.uniform(0.0, side, n0)
    n_genes = 200
    probs = 1.0 / np.arange(1, n_genes + 1, dtype=np.float64)
    probs /= probs.sum()
    g = rng.choice(n_genes, size=n0, p=probs).astype(np.int32)
    ix = rng.integers(0, n0, size=nd)
    if sigma_d > 0.0:
        ang = rng.uniform(0.0, 2.0 * np.pi, size=nd)
        rad = rng.rayleigh(sigma_d, size=nd)
        xd, yd = x[ix] + rad * np.cos(ang), y[ix] + rad * np.sin(ang)
    else:
        xd, yd = x[ix].copy(), y[ix].copy()
    res = septum.segment(
        np.concatenate([x, xd]),
        np.concatenate([y, yd]),
        np.concatenate([g, g[ix]]),
        n_threads=4,
    )
    assert res.n_cells == 0, f"n={n_tx}, sigma_d={sigma_d}: got {res.n_cells} cells"
    assert res.assigned_fraction == 0.0


def test_wide_gene_panel_poisson_null() -> None:
    """Wide-input panel (G=20,000 genes) runs cleanly and returns 0 cells on Poisson null."""
    rng = np.random.default_rng(23)
    n_tx, n_genes = 4_000, 20_000
    x = rng.uniform(0.0, 100.0, n_tx)
    y = rng.uniform(0.0, 100.0, n_tx)
    g = rng.integers(0, n_genes, size=n_tx, dtype=np.int32)
    res = septum.segment(x, y, g, n_threads=4)
    assert res.n_cells == 0
    assert res.diagnostics["nan_count"] == 0


def test_zero_rng_global_seed_invariance() -> None:
    """Global NumPy RNG state never affects segment() output."""
    rng = np.random.default_rng(31)
    xs, ys, gs = [], [], []
    for cx, cy, ct in [(20, 20, 0), (50, 20, 1), (20, 50, 2), (50, 50, 3)] * 5:
        rad = 4.0 * np.sqrt(rng.uniform(0, 1, 60))
        ang = rng.uniform(0, 2 * np.pi, 60)
        xs.append(cx + rng.uniform(-0.5, 0.5) + rad * np.cos(ang))
        ys.append(cy + rng.uniform(-0.5, 0.5) + rad * np.sin(ang))
        gs.append(rng.integers(ct * 10, (ct + 1) * 10, size=60, dtype=np.int32))
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    np.random.seed(1)
    r1 = septum.segment(x, y, g, n_threads=2)
    np.random.seed(99999)
    r2 = septum.segment(x, y, g, n_threads=2)
    assert np.array_equal(r1.cell_id, r2.cell_id)
    assert np.array_equal(r1.posterior, r2.posterior)


def test_packaging_polygons_extra_and_explicit_fallback_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """pyproject.toml declares the polygons extra, and auto/cpu warn loudly when _core is absent."""
    pp = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pp.read_text(encoding="utf-8"))
    opt = data["project"]["optional-dependencies"]
    assert "polygons" in opt and any("shapely" in d for d in opt["polygons"])
    assert "all" in opt

    monkeypatch.setattr(_solver, "_cpp_mod", None)
    with warnings.catch_warnings(record=True) as rec_auto:
        warnings.simplefilter("always")
        _, name_auto = _solver._select_kernels("auto", 100)
    assert name_auto == "cpu_reference"
    assert any(issubclass(w.category, RuntimeWarning) for w in rec_auto)

    with warnings.catch_warnings(record=True) as rec_ref:
        warnings.simplefilter("always")
        _, name_ref = _solver._select_kernels("reference", 100)
    assert name_ref == "reference"
    assert len(rec_ref) == 0
