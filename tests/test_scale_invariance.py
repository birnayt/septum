from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import septum
from conftest import canonicalize, make_two_type_fixture

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


def _make_stacked_3d_fixture(seed: int = 100, identical_xy: bool = False):
    rng = np.random.default_rng(seed)
    xs, ys, zs, gs, pr = [], [], [], [], []
    cid = 1
    for i, (cx, cy) in enumerate([(20.0, 20.0), (50.0, 20.0), (20.0, 50.0), (50.0, 50.0)]):
        m = 70
        nuc_xy_pair: tuple[np.ndarray, np.ndarray] | None = None
        for layer, z0 in enumerate([2.0, 12.0]):
            rad = 5.0 * np.sqrt(rng.uniform(0.0, 1.0, m))
            ang = rng.uniform(0.0, 2.0 * np.pi, m)
            lx = cx + rad * np.cos(ang)
            ly = cy + rad * np.sin(ang)
            p_cell = np.where(rad < 2.8, cid, 0).astype(np.int32)
            if identical_xy:
                nuc = p_cell > 0
                if layer == 0:
                    # Exact bit-identical nuclear (x, y) reused across both stacked layers
                    # guarantees identical prior centroids (cx_p, cy_p) and triggers the
                    # cKDTree k=2 self-match tie path deterministically.
                    nuc_xy_pair = (lx[nuc].copy(), ly[nuc].copy())
                else:
                    assert nuc_xy_pair is not None
                    n_nuc = nuc_xy_pair[0].size
                    p_cell[:] = 0
                    p_cell[:n_nuc] = cid
                    lx[:n_nuc] = nuc_xy_pair[0]
                    ly[:n_nuc] = nuc_xy_pair[1]
            xs.append(lx)
            ys.append(ly)
            zs.append(z0 + rng.normal(0.0, 1.0, m))
            ct = (2 * i + layer) % 4
            gs.append(rng.integers(ct * 5, (ct + 1) * 5, m, dtype=np.int32))
            pr.append(p_cell)
            cid += 1
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(zs),
        np.concatenate(gs),
        np.concatenate(pr),
    )


def _make_stainfree_3d_fixture(seed: int = 101):
    rng = np.random.default_rng(seed)
    xs, ys, zs, gs = [], [], [], []
    for i, (cx, cy) in enumerate([(20.0, 20.0), (50.0, 20.0), (20.0, 50.0), (50.0, 50.0)]):
        for layer, z0 in enumerate([2.0, 14.0]):
            m = 100
            rad = 4.5 * np.sqrt(rng.uniform(0.0, 1.0, m))
            ang = rng.uniform(0.0, 2.0 * np.pi, m)
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            zs.append(z0 + rng.normal(0.0, 0.8, m))
            ct = (2 * i + layer) % 4
            gs.append(rng.integers(ct * 6, (ct + 1) * 6, m, dtype=np.int32))
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(zs),
        np.concatenate(gs),
    )


@pytest.mark.parametrize("backend", ["reference", "cpu"])
def test_3d_isotropic_and_axial_scale_invariance_prior(backend: str):
    x, y, z, g, pr = _make_stacked_3d_fixture(seed=100)
    r_base = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend=backend, n_threads=1)
    assert r_base.diagnostics["dim"] == 3
    assert r_base.n_cells == 8
    base_cid = canonicalize(r_base.cell_id)
    base_wz = r_base.diagnostics["w_z"]

    for sxy, sz in [(1e-6, 1e-6), (1e6, 1e6), (1.0, 1e-6), (1.0, 1e6), (1.0, 1e-12), (1.0, 1e12)]:
        r = septum.segment(x * sxy, y * sxy, g, z=z * sz, prior_cell_id=pr, backend=backend, n_threads=1)
        assert r.diagnostics["dim"] == 3
        assert r.n_cells == 8
        assert np.array_equal(canonicalize(r.cell_id), base_cid)
        assert np.isclose(r.diagnostics["w_z"] * sz, base_wz, rtol=1e-6)
        assert np.all(np.isfinite(r.posterior))


def test_3d_stainfree_axial_scale_invariance():
    x, y, z, g = _make_stainfree_3d_fixture(seed=101)
    r_base = septum.segment(x, y, g, z=z, backend="cpu", n_threads=1)
    assert r_base.diagnostics["dim"] == 3
    base_wz = r_base.diagnostics["w_z"]
    assert base_wz > 0.0

    for sz in (1e-8, 1e-6, 1e6, 1e8):
        r = septum.segment(x, y, g, z=z * sz, backend="cpu", n_threads=1)
        assert r.diagnostics["dim"] == 3
        assert np.isclose(r.diagnostics["w_z"] * sz, base_wz, rtol=1e-6)
        assert np.array_equal(canonicalize(r.cell_id), canonicalize(r_base.cell_id))


def test_small_physical_z_units_unit_std_zn_threshold_shift():
    # Pin the intentional shift from raw-z _EPS (1e-12) guards to unit-std zn guards:
    # very small physical z units (where raw var_z_in < 1e-12 or raw dz_med < 1e-12)
    # preserve scale-invariant w_z and 3D segmentation instead of suppressing w_z_pr / w_z_sf.
    x, y, z, g, pr = _make_stacked_3d_fixture(seed=107)
    r_base = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend="cpu", n_threads=1)
    assert r_base.diagnostics["dim"] == 3
    base_cid = canonicalize(r_base.cell_id)
    base_wz = r_base.diagnostics["w_z"]
    for sz in (1e-7, 1e-9):
        raw_var_z = float(np.var(z[pr == 1] * sz))
        assert raw_var_z < 1e-12
        r = septum.segment(x, y, g, z=z * sz, prior_cell_id=pr, backend="cpu", n_threads=1)
        assert r.diagnostics["dim"] == 3
        assert r.n_cells == 8
        assert np.array_equal(canonicalize(r.cell_id), base_cid)
        assert np.isclose(r.diagnostics["w_z"] * sz, base_wz, rtol=1e-6)

    xsf, ysf, zsf, gsf = _make_stainfree_3d_fixture(seed=108)
    r_sf_base = septum.segment(xsf, ysf, gsf, z=zsf, backend="cpu", n_threads=1)
    assert r_sf_base.diagnostics["dim"] == 3
    sz_sf = 1e-13
    _, nn_sf = cKDTree(np.column_stack([xsf, ysf])).query(np.column_stack([xsf, ysf]), k=11)
    raw_dz_med = float(np.median(np.abs((zsf[:, None] - zsf[nn_sf[:, 1:]]) * sz_sf)))
    assert raw_dz_med < 1e-12
    r_sf = septum.segment(xsf, ysf, gsf, z=zsf * sz_sf, backend="cpu", n_threads=1)
    assert r_sf.diagnostics["dim"] == 3
    assert np.array_equal(canonicalize(r_sf.cell_id), canonicalize(r_sf_base.cell_id))
    assert np.isclose(r_sf.diagnostics["w_z"] * sz_sf, r_sf_base.diagnostics["w_z"], rtol=1e-6)


def test_3d_identical_xy_stacked_nuclei_no_self_match_bias():
    x, y, z, g, pr = _make_stacked_3d_fixture(seed=102, identical_xy=True)
    # Verify paired prior centroids are literally bit-identical and trigger cKDTree self-ties.
    c_ids = np.unique(pr[pr > 0])
    cx = np.array([float(np.mean(x[pr == c])) for c in c_ids])
    cy = np.array([float(np.mean(y[pr == c])) for c in c_ids])
    cz = np.array([float(np.mean(z[pr == c])) for c in c_ids])
    assert np.array_equal(cx[0::2], cx[1::2])
    assert np.array_equal(cy[0::2], cy[1::2])
    _, cnn = cKDTree(np.column_stack([cx, cy])).query(np.column_stack([cx, cy]), k=2)
    if not np.any(cnn[:, 0] != np.arange(c_ids.size)):
        pytest.skip("SciPy cKDTree did not return a self-tie in column 0 for exact duplicate centroids.")

    r_exact = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend="cpu", n_threads=1)
    assert r_exact.diagnostics["dim"] == 3
    assert r_exact.n_cells == 8

    # Exact non-self analytical w_z_pr (independent of cKDTree tie-breaking)
    pos = pr > 0
    inv_p = pr[pos] - 1
    r0 = r_exact.diagnostics["r0"]
    kappa = r_exact.diagnostics["kappa_prior"]
    xn_p = (x[pos] - np.median(x)) / r0
    yn_p = (y[pos] - np.median(y)) / r0
    cxn = np.bincount(inv_p, weights=xn_p, minlength=8) / np.bincount(inv_p, minlength=8)
    cyn = np.bincount(inv_p, weights=yn_p, minlength=8) / np.bincount(inv_p, minlength=8)
    var_xy_in = 0.5 * float(np.mean((xn_p - cxn[inv_p]) ** 2 + (yn_p - cyn[inv_p]) ** 2))
    var_z_in = float(np.mean((z[pos] - cz[inv_p]) ** 2))
    dz_pair = cz[0::2] - cz[1::2]
    var_z_b = 0.5 * float(np.mean(dz_pair * dz_pair))
    icc_z = var_z_b / (var_z_b + var_z_in)
    expected_wz_pr = icc_z * math.sqrt(var_xy_in / var_z_in)
    # Must match the non-self prior term closely (allowing ~0.2% from the (1-kappa)*w_z_sf term)
    # rather than shifting downward when cKDTree k=2 self-matching halves var_z_b.
    assert np.isclose(r_exact.diagnostics["w_z"], kappa * expected_wz_pr, rtol=5e-3)


def test_constant_non_dyadic_z_matches_2d_exactly():
    x, y, _, g, pr = _make_stacked_3d_fixture(seed=103)
    r_2d = septum.segment(x, y, g, z=None, prior_cell_id=pr, backend="cpu", n_threads=1)
    for val in (0.0, 1.1, 1e15):
        r_cz = septum.segment(x, y, g, z=np.full_like(x, val), prior_cell_id=pr, backend="cpu", n_threads=1)
        assert r_cz.diagnostics["dim"] == 2
        assert r_cz.diagnostics["w_z"] == 0.0
        assert np.array_equal(r_cz.cell_id, r_2d.cell_id)
        assert np.array_equal(r_cz.posterior, r_2d.posterior)


@pytest.mark.parametrize("backend", ["reference", "cpu"])
def test_extreme_finite_2d_coordinate_scales_no_overflow_or_underflow(backend: str):
    x, y, g, pr, _, _ = make_two_type_fixture(seed=104, n_cells=8, tx_per_cell=80)
    r_base = septum.segment(x, y, g, prior_cell_id=pr, backend=backend, n_threads=1)
    assert r_base.n_cells == 8
    base_cid = canonicalize(r_base.cell_id)
    base_r0 = r_base.diagnostics["r0"]

    for sf in (1e160, 1e-60, 1e-160):
        r = septum.segment(x * sf, y * sf, g, prior_cell_id=pr, backend=backend, n_threads=1)
        assert r.n_cells == 8
        assert r.diagnostics["nan_count"] == 0
        assert np.all(np.isfinite(r.posterior))
        assert np.isfinite(r.diagnostics["r0"])
        assert np.isclose(r.diagnostics["r0"] / sf, base_r0, rtol=1e-12)
        assert np.array_equal(canonicalize(r.cell_id), base_cid)


def test_unconditional_pow2_scaling_and_huge_weights_and_centering_overflow():
    x, y, g, pr, _, _ = make_two_type_fixture(seed=105, n_cells=8, tx_per_cell=80)
    # Exact power-of-two scaling is bit-identical across the entire normal float64 range
    x_u = x / 100.0
    y_u = y / 100.0
    r_ref = septum.segment(x_u, y_u, g, prior_cell_id=pr, backend="cpu", n_threads=1)
    for exp in (-530, -256, 255, 257, 530):
        sf = 2.0 ** exp
        r = septum.segment(x_u * sf, y_u * sf, g, prior_cell_id=pr, backend="cpu", n_threads=1)
        assert np.array_equal(r.cell_id, r_ref.cell_id)
        assert np.array_equal(r.posterior, r_ref.posterior)
        assert np.isclose(r.diagnostics["r0"] / sf, r_ref.diagnostics["r0"], rtol=1e-12)

    # Large coordinates combined with large weights must not overflow g_mr2
    w_big = np.full(len(x), 1e6, dtype=np.float64)
    r_w = septum.segment(x * 1e150, y * 1e150, g, prior_cell_id=pr, weights=w_big, backend="cpu", n_threads=1)
    assert r_w.n_cells == 8
    assert np.all(np.isfinite(r_w.posterior))

    # Coordinates spanning near float64 max where (x - median(x)) would overflow without pre-scaling
    xc = x - float(np.median(x))
    yc = y - float(np.median(y))
    x_span = xc / float(np.max(np.abs(xc))) * 1e307
    y_span = yc / float(np.max(np.abs(yc))) * 1e307
    r_max = septum.segment(x_span, y_span, g, prior_cell_id=pr, backend="cpu", n_threads=1)
    assert r_max.n_cells == 8
    assert r_max.diagnostics["nan_count"] == 0
    assert np.all(np.isfinite(r_max.posterior))
    assert np.isfinite(r_max.diagnostics["r0"])


def test_diagnostics_overflow_clamp_preserves_nan():
    from septum.solver import _clamp_overflow

    fmax = float(np.finfo(np.float64).max)
    assert math.isnan(_clamp_overflow(float("nan")))
    assert _clamp_overflow(float("inf")) == fmax
    assert _clamp_overflow(float("-inf")) == -fmax
    assert _clamp_overflow(1.5) == 1.5

    # End-to-end subnormal z forces genuine physical w_z overflow while keeping inference finite
    x, y, z, g, pr = _make_stacked_3d_fixture(seed=100)
    r_sub = septum.segment(x, y, g, z=z * 1e-320, prior_cell_id=pr, backend="cpu", n_threads=1)
    assert r_sub.diagnostics["dim"] == 3
    assert r_sub.n_cells == 8
    assert r_sub.diagnostics["w_z"] == fmax
    assert r_sub.diagnostics["nan_count"] == 0


def test_3d_extreme_scales_reflections_and_discrete_focal_planes():
    x, y, z, g, pr = _make_stacked_3d_fixture(seed=106)
    # Quantize z onto discrete 0.75-um focal planes (matching real Xenium z-stacks)
    z_q = np.round(z / 0.75) * 0.75
    r_base = septum.segment(x, y, g, z=z_q, prior_cell_id=pr, backend="cpu", n_threads=1)
    assert r_base.diagnostics["dim"] == 3
    assert r_base.n_cells == 8
    base_cid = canonicalize(r_base.cell_id)
    base_wz = r_base.diagnostics["w_z"]

    # Exact power-of-two scaling across 320+ orders of magnitude and mirror reflections
    for sx, sy, sz in [
        (2.0 ** 530, 2.0 ** 530, 2.0 ** 530),
        (2.0 ** -530, 2.0 ** -530, 2.0 ** -530),
        (-1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0),
    ]:
        r = septum.segment(x * sx, y * sy, g, z=z_q * sz, prior_cell_id=pr, backend="cpu", n_threads=1)
        assert r.diagnostics["dim"] == 3
        assert r.n_cells == 8
        assert np.all(np.isfinite(r.posterior))
        assert np.array_equal(canonicalize(r.cell_id), base_cid)
        assert np.isclose(r.diagnostics["w_z"] * abs(sz), base_wz, rtol=1e-12)

    r3 = septum.segment(x, y, g, z=z_q * 3.0, prior_cell_id=pr, backend="cpu", n_threads=1)
    assert r3.diagnostics["dim"] == 3
    assert r3.n_cells == 8
    assert np.all(np.isfinite(r3.posterior))
    assert np.array_equal(canonicalize(r3.cell_id), base_cid)
    assert np.isclose(r3.diagnostics["w_z"] * 3.0, base_wz, rtol=1e-6)
