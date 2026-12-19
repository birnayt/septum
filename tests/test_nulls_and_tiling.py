from __future__ import annotations

import numpy as np
import septum
from septum.solver import _segment_single
from septum.tiling import segment_tiled
from conftest import canonicalize, make_two_type_fixture


def _zipf(G: int, alpha: float = 1.1) -> np.ndarray:
    p = np.arange(1, G + 1, dtype=np.float64) ** (-alpha)
    return p / p.sum()


def test_homogeneous_poisson_nulls_2d_3d_and_small_n():
    for N in (300, 1000, 5000):
        rng = np.random.default_rng(314 + N)
        x = rng.uniform(0, 300, N)
        y = rng.uniform(0, 300, N)
        g = rng.integers(0, 50, N, dtype=np.int32)
        r2 = septum.segment(x, y, g, backend="cpu", n_threads=2)
        assert r2.assigned_fraction == 0.0 and r2.n_cells == 0
    z = rng.uniform(0, 15, 5000)
    r3 = septum.segment(x, y, g, z=z, backend="cpu", n_threads=2)
    assert r3.assigned_fraction == 0.0 and r3.n_cells == 0


def test_inhomogeneous_adversarial_nulls_return_zero_cells():
    """Ramp, Gaussian bump, pure Gaussian, heavy-tailed t3, flat 2-zone, smooth gradient, and ramp+fake nuclei."""
    rng = np.random.default_rng(11)
    n = 15000
    p1 = _zipf(100, 1.1)
    p2 = p1[::-1].copy()

    # Linear density ramp 1x -> 6x
    u = rng.uniform(0, 1, n * 3)
    xr = u[rng.uniform(0, 1, n * 3) < (1 + 5 * u) / 6][:n] * 500
    yr = rng.uniform(0, 500, n)
    gr = rng.choice(100, size=n, p=p1).astype(np.int32)
    assert septum.segment(xr, yr, gr, backend="cpu", n_threads=2).n_cells == 0

    # Ramp + random fake nuclei
    pr = np.zeros(n, dtype=np.int32)
    cid = 1
    for _ in range(150):
        cx, cy = rng.uniform(15, 485), rng.uniform(15, 485)
        m = ((xr - cx) ** 2 + (yr - cy) ** 2 <= 36.0) & (pr == 0)
        if m.sum() >= 3:
            pr[m] = cid
            cid += 1
    assert septum.segment(xr, yr, gr, prior_cell_id=pr, backend="cpu", n_threads=2).n_cells == 0

    # Broad Gaussian bump, pure Gaussian cloud, heavy-tailed t3 cloud
    nb = n // 2
    assert septum.segment(
        np.concatenate([rng.uniform(0, 500, n - nb), rng.normal(250, 60, nb)]),
        np.concatenate([rng.uniform(0, 500, n - nb), rng.normal(250, 60, nb)]),
        rng.choice(100, n, p=p1).astype(np.int32), backend="cpu", n_threads=2,
    ).n_cells == 0
    assert septum.segment(
        rng.normal(0, 100, n), rng.normal(0, 100, n),
        rng.choice(100, n, p=p1).astype(np.int32), backend="cpu", n_threads=2,
    ).n_cells == 0
    assert septum.segment(
        rng.standard_t(3, n) * 50, rng.standard_t(3, n) * 50,
        rng.choice(100, n, p=p1).astype(np.int32), backend="cpu", n_threads=2,
    ).n_cells == 0

    # Flat density, 2 expression zones & smooth gradient
    xe, ye = rng.uniform(0, 500, n), rng.uniform(0, 500, n)
    assert septum.segment(
        xe, ye, np.where(xe < 250, rng.choice(100, n, p=p1), rng.choice(100, n, p=p2)).astype(np.int32),
        backend="cpu", n_threads=2,
    ).n_cells == 0
    assert septum.segment(
        xe, ye, np.where(rng.uniform(0, 1, n) < xe / 500, rng.choice(100, n, p=p1), rng.choice(100, n, p=p2)).astype(np.int32),
        backend="cpu", n_threads=2,
    ).n_cells == 0


def test_binned_duplicate_coords_row_permutation_invariance():
    rng = np.random.default_rng(77)
    x, y, g, _, _, _ = make_two_type_fixture(seed=77, n_cells=12, tx_per_cell=120, G=24)
    xg = np.round(x / 2.0) * 2.0
    yg = np.round(y / 2.0) * 2.0
    w = rng.integers(1, 4, len(xg)).astype(np.float64)
    r0 = septum.segment(xg, yg, g, weights=w, backend="cpu", n_threads=2)
    base = canonicalize(r0.cell_id)
    for sd in (1, 2, 3):
        pm = np.random.default_rng(sd).permutation(len(xg))
        inv = np.argsort(pm)
        rp = septum.segment(xg[pm], yg[pm], g[pm], weights=w[pm], backend="cpu", n_threads=2)
        assert np.array_equal(base, canonicalize(rp.cell_id[inv]))


def test_real_2x2_tiling_preserves_stainfree_and_prior_seam_cells():
    rng = np.random.default_rng(555)
    xs, ys, gs, yt, pr = [], [], [], [], []
    cid = 1
    for ix in range(22):
        for iy in range(22):
            cx, cy = 4.0 + ix * 16.0, 4.0 + iy * 16.0
            rad = 4.8 * np.sqrt(rng.uniform(0, 1, 55))
            ang = rng.uniform(0, 2 * np.pi, 55)
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            ct = (ix * 3 + iy) % 4
            gs.append(rng.integers(ct * 10, (ct + 1) * 10, 55, dtype=np.int64))
            yt.append(np.full(55, cid, dtype=np.int64))
            pr.append(np.where(rad <= 2.6, cid, 0).astype(np.int64))
            cid += 1
    n_bg = 3500
    xs.append(rng.uniform(0, 360, n_bg))
    ys.append(rng.uniform(0, 360, n_bg))
    gs.append(rng.integers(0, 40, n_bg, dtype=np.int64))
    yt.append(np.zeros(n_bg, dtype=np.int64))
    pr.append(np.zeros(n_bg, dtype=np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs)
    y_true = np.concatenate(yt); prior = np.concatenate(pr); w = np.ones(len(x))
    xm, ym = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    seam_fg = (y_true > 0) & ((np.abs(x - xm) <= 3.5) | (np.abs(y - ym) <= 3.5))

    # Stain-free real 2x2 tiling
    ct, pt, dg = segment_tiled(x, y, g, None, None, w, "cpu", 2, target_core_tx=7000)
    assert dg["tiled"] is True
    assert dg["n_tiles_x"] >= 2 and dg["n_tiles_y"] >= 2
    assert isinstance(dg["n_tiles_grid"], str)
    assert dg["nan_count"] == 0
    assert np.mean(ct[seam_fg] > 0) > 0.85
    # Verify 1t == 4t determinism on tiled path
    ct4, pt4, _ = segment_tiled(x, y, g, None, None, w, "cpu", 4, target_core_tx=7000)
    assert np.array_equal(ct, ct4)
    assert np.allclose(pt, pt4, atol=1e-12)

    # Prior-assisted real 2x2 tiling
    cp, pp, dgp = segment_tiled(x, y, g, None, prior, w, "cpu", 2, target_core_tx=7000)
    assert dgp["tiled"] is True
    assert np.mean(cp[seam_fg] > 0) > 0.90
    assert np.all((pp[cp == 0] >= 0.0) & (pp[cp == 0] <= 1.0))
    assert np.all((pt[ct == 0] >= 0.0) & (pt[ct == 0] <= 1.0))
    assert np.all(np.isfinite(pt)) and np.all(np.isfinite(pp))


def test_unseen_null_shapes_exponential_ramp_and_step():
    rng = np.random.default_rng(2026)
    n = 15000
    p = _zipf(100, 1.1)
    # Exponential ramp 1x -> 50x
    u = rng.uniform(0, 1, n * 10)
    xe = u[rng.uniform(0, 1, n * 10) < (50.0 ** (u - 1.0))][:n] * 500
    ye = rng.uniform(0, 500, n)
    ge = rng.choice(100, n, p=p).astype(np.int32)
    assert septum.segment(xe, ye, ge, backend="cpu", n_threads=2).n_cells == 0

    # Sharp 1x|4x density step (must stay <= 5% assigned)
    n1 = n // 5
    n2 = n - n1
    xs = np.concatenate([rng.uniform(0, 250, n1), rng.uniform(250, 500, n2)])
    ys = rng.uniform(0, 500, n)
    gs = rng.choice(100, n, p=p).astype(np.int32)
    assert septum.segment(xs, ys, gs, backend="cpu", n_threads=2).assigned_fraction < 0.05


def test_v020_curved_gaussian_fake_nuclei_and_extreme_panels():
    rng = np.random.default_rng(19)
    n = 15000
    p1 = _zipf(100, 1.1)
    # Curved Gaussian cloud with fake circles centered on random transcripts
    xg, yg = rng.normal(0, 100, n), rng.normal(0, 100, n)
    gg = rng.choice(100, n, p=p1).astype(np.int32)
    pr = np.zeros(n, dtype=np.int32)
    cid = 1
    for idx in rng.choice(n, 200, replace=False):
        m = ((xg - xg[idx]) ** 2 + (yg - yg[idx]) ** 2 <= 36.0) & (pr == 0)
        if m.sum() >= 3:
            pr[m] = cid
            cid += 1
    assert septum.segment(xg, yg, gg, prior_cell_id=pr, backend="cpu", n_threads=2).n_cells == 0
    # Extreme panel sizes G=8 and G=5000
    xe, ye = rng.uniform(0, 500, n), rng.uniform(0, 500, n)
    assert septum.segment(xe, ye, rng.choice(8, n, p=_zipf(8, 2.5)).astype(np.int32), backend="cpu", n_threads=2).n_cells == 0
    assert septum.segment(xe, ye, rng.choice(5000, n, p=_zipf(5000, 1.2)).astype(np.int32), backend="cpu", n_threads=2).n_cells == 0


def test_small_prior_cells_survive_in_dense_tissue():
    """Regression test: small prior-anchored cells must not be pruned by the unanchored mass floor."""
    rng = np.random.default_rng(42)
    xs, ys, gs, yt, pr = [], [], [], [], []
    centers = []
    while len(centers) < 35:
        cx, cy = rng.uniform(15, 245), rng.uniform(15, 245)
        if all((cx - ax) ** 2 + (cy - ay) ** 2 >= 26 ** 2 for ax, ay in centers):
            centers.append((cx, cy))
    for i, (cx, cy) in enumerate(centers):
        cid = i + 1
        ntx, r, rn, ct = (700, 6.0, 4.0, 0) if i < 25 else (30, 3.0, 2.4, 1)
        rad = r * np.sqrt(rng.uniform(0, 1, ntx))
        ang = rng.uniform(0, 2 * np.pi, ntx)
        xs.append(cx + rad * np.cos(ang))
        ys.append(cy + rad * np.sin(ang))
        gs.append(rng.integers(ct * 20, (ct + 1) * 20, ntx, dtype=np.int32))
        yt.append(np.full(ntx, cid, np.int64))
        pr.append(np.where(rad <= rn, cid, 0))
    xs.append(rng.uniform(0, 260, 2500))
    ys.append(rng.uniform(0, 260, 2500))
    gs.append(rng.integers(0, 40, 2500, dtype=np.int32))
    yt.append(np.zeros(2500, np.int64))
    pr.append(np.zeros(2500, np.int64))
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    y_true, prior = np.concatenate(yt), np.concatenate(pr)
    res = septum.segment(x, y, g, prior_cell_id=prior, backend="cpu", n_threads=2)
    rec = sum(1 for c in range(26, 36) if np.mean(res.cell_id[y_true == c] > 0) >= 0.5)
    assert rec == 10


def test_out_of_section_cytoplasm_cells_found_with_dense_nuclei():
    """Regression test: cytoplasm-only cells (no nucleus in section) survive when nuclei are 2.3x-5.5x denser."""
    for nuc_ratio in (2.3, 5.5):
        rng = np.random.default_rng(77)
        xs, ys, gs, yt, pr = [], [], [], [], []
        ctrs = []
        while len(ctrs) < 80:
            cx, cy = rng.uniform(12, 248), rng.uniform(12, 248)
            if all((cx - ax) ** 2 + (cy - ay) ** 2 >= 18 ** 2 for ax, ay in ctrs):
                ctrs.append((cx, cy))
        r_cell, r_nuc = 5.5, 2.6
        n_cyto = 120
        n_nuc = int(round(n_cyto * (r_nuc ** 2 / (r_cell ** 2 - r_nuc ** 2)) * nuc_ratio))
        for i, (cx, cy) in enumerate(ctrs):
            cid = i + 1
            ct = i % 4
            if i < 60:
                rc = np.sqrt(rng.uniform(r_nuc ** 2, r_cell ** 2, n_cyto))
                ac = rng.uniform(0, 2 * np.pi, n_cyto)
                rn = r_nuc * np.sqrt(rng.uniform(0, 1, n_nuc))
                an = rng.uniform(0, 2 * np.pi, n_nuc)
                xs.extend([cx + rc * np.cos(ac), cx + rn * np.cos(an)])
                ys.extend([cy + rc * np.sin(ac), cy + rn * np.sin(an)])
                ntot = n_cyto + n_nuc
                gs.append(rng.integers(ct * 15, (ct + 1) * 15, ntot, dtype=np.int32))
                yt.append(np.full(ntot, cid, np.int64))
                pr.extend([np.zeros(n_cyto, np.int64), np.full(n_nuc, cid, np.int64)])
            else:
                n_oo = int(round(n_cyto * (r_cell ** 2 / (r_cell ** 2 - r_nuc ** 2))))
                rc = r_cell * np.sqrt(rng.uniform(0, 1, n_oo))
                ac = rng.uniform(0, 2 * np.pi, n_oo)
                xs.append(cx + rc * np.cos(ac))
                ys.append(cy + rc * np.sin(ac))
                gs.append(rng.integers(ct * 15, (ct + 1) * 15, n_oo, dtype=np.int32))
                yt.append(np.full(n_oo, cid, np.int64))
                pr.append(np.zeros(n_oo, np.int64))
        n_bg = int(0.18 * sum(len(a) for a in xs))
        xs.append(rng.uniform(0, 260, n_bg))
        ys.append(rng.uniform(0, 260, n_bg))
        gs.append(rng.integers(0, 60, n_bg, dtype=np.int32))
        yt.append(np.zeros(n_bg, np.int64))
        pr.append(np.zeros(n_bg, np.int64))
        x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
        y_true, prior = np.concatenate(yt), np.concatenate(pr)
        res = septum.segment(x, y, g, prior_cell_id=prior, backend="cpu", n_threads=2)
        found = sum(1 for c in range(61, 81) if np.mean(res.cell_id[y_true == c] > 0) >= 0.5)
        assert found == 20, f"nuc_ratio={nuc_ratio} found only {found}/20"
