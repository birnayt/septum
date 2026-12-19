from __future__ import annotations

import numpy as np


def make_two_type_fixture(seed: int = 42, n_cells: int = 8, tx_per_cell: int = 90, bg_frac: float = 0.15, G: int = 24, K: int = 4):
    rng = np.random.default_rng(seed)
    box = 80.0
    probs = np.full((K, G), 0.003, dtype=np.float64)
    mp = G // K
    for k in range(K):
        probs[k, k * mp : (k + 1) * mp] = 1.0
    probs /= probs.sum(axis=1, keepdims=True)

    centers = []
    for _ in range(n_cells * 200):
        if len(centers) >= n_cells:
            break
        cx, cy = rng.uniform(10.0, box - 10.0), rng.uniform(10.0, box - 10.0)
        if all((cx - ox) ** 2 + (cy - oy) ** 2 >= 18.0 ** 2 for ox, oy in centers):
            centers.append((cx, cy))

    xs, ys, gs, yt, pr = [], [], [], [], []
    for i, (cx, cy) in enumerate(centers):
        cid = i + 1
        ct = i % K
        r = 5.0
        rad = r * np.sqrt(rng.uniform(0.0, 1.0, size=tx_per_cell))
        ang = rng.uniform(0.0, 2.0 * np.pi, size=tx_per_cell)
        lx, ly = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
        is_nuc = rad <= 2.8
        gene = rng.choice(G, size=tx_per_cell, p=probs[ct]).astype(np.int32)
        p = np.where(is_nuc, cid, 0).astype(np.int32)
        xs.append(lx); ys.append(ly); gs.append(gene)
        yt.append(np.full(tx_per_cell, cid, dtype=np.int32)); pr.append(p)

    n_fg = n_cells * tx_per_cell
    n_bg = int(round(n_fg * bg_frac / (1.0 - bg_frac)))
    xs.append(rng.uniform(0.0, box, size=n_bg))
    ys.append(rng.uniform(0.0, box, size=n_bg))
    gs.append(rng.choice(G, size=n_bg, p=probs.mean(axis=0)).astype(np.int32))
    yt.append(np.zeros(n_bg, dtype=np.int32))
    pr.append(np.zeros(n_bg, dtype=np.int32))

    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs)
    y_true = np.concatenate(yt); prior = np.concatenate(pr)
    perm = rng.permutation(len(x))
    return x[perm], y[perm], g[perm], prior[perm], y_true[perm], G


def canonicalize(cid: np.ndarray) -> np.ndarray:
    arr = np.asarray(cid, dtype=np.int64)
    out = np.zeros_like(arr)
    pos = arr > 0
    if not np.any(pos):
        return out
    vals = arr[pos]
    u, first, inv = np.unique(vals, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="mergesort")
    remap = np.empty(len(u), dtype=np.int64)
    remap[order] = np.arange(1, len(u) + 1, dtype=np.int64)
    out[pos] = remap[inv]
    return out
