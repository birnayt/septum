from __future__ import annotations

import numpy as np
import pytest
import septum
from conftest import make_two_type_fixture


def test_cpu_matches_reference_prior_and_stainfree():
    x, y, g, pr, _, _ = make_two_type_fixture(seed=99, n_cells=6, tx_per_cell=75)
    for prior_arg in (pr, None):
        r_ref = septum.segment(x, y, g, prior_cell_id=prior_arg, backend="reference", n_threads=1)
        r_cpu = septum.segment(x, y, g, prior_cell_id=prior_arg, backend="cpu", n_threads=4)
        assert r_ref.diagnostics["backend"] == "reference"
        assert np.array_equal(r_ref.cell_id, r_cpu.cell_id)
        assert np.max(np.abs(r_ref.posterior - r_cpu.posterior)) < 1e-11


def test_cpu_matches_reference_3d():
    rng = np.random.default_rng(100)
    xs, ys, zs, gs, pr = [], [], [], [], []
    cid = 1
    for i, (cx, cy) in enumerate([(20.0, 20.0), (50.0, 20.0), (20.0, 50.0), (50.0, 50.0)]):
        for layer, z0 in enumerate([2.0, 12.0]):
            m = 70
            rad = 5.0 * np.sqrt(rng.uniform(0, 1, m))
            ang = rng.uniform(0, 2 * np.pi, m)
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            zs.append(z0 + rng.normal(0, 1.0, m))
            ct = (2 * i + layer) % 4
            gs.append(rng.integers(ct * 5, (ct + 1) * 5, m, dtype=np.int32))
            pr.append(np.where(rad < 2.8, cid, 0).astype(np.int32))
            cid += 1
    x = np.concatenate(xs); y = np.concatenate(ys); z = np.concatenate(zs)
    g = np.concatenate(gs); p = np.concatenate(pr)
    r_ref = septum.segment(x, y, g, z=z, prior_cell_id=p, backend="reference")
    r_cpu = septum.segment(x, y, g, z=z, prior_cell_id=p, backend="cpu", n_threads=4)
    assert np.array_equal(r_ref.cell_id, r_cpu.cell_id)
    assert np.max(np.abs(r_ref.posterior - r_cpu.posterior)) < 1e-11
    assert r_cpu.n_cells == 8


def test_cuda_parity_when_available():
    from septum import cuda_backend
    if not cuda_backend.is_available():
        pytest.skip("CUDA device not available")
    x, y, g, pr, _, _ = make_two_type_fixture(seed=101, n_cells=6, tx_per_cell=75)
    r_cpu = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
    r_cu = septum.segment(x, y, g, prior_cell_id=pr, backend="cuda", n_threads=1)
    assert np.array_equal(r_cpu.cell_id, r_cu.cell_id)
    assert np.max(np.abs(r_cpu.posterior - r_cu.posterior)) < 1e-6
