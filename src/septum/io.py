"""Input loaders for standard subcellular spatial transcriptomics formats."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


def _decode_str(series):
    if series.dtype == object and len(series) and isinstance(series.iloc[0], bytes):
        return series.str.decode("utf-8")
    return series.astype(str)


def load_transcripts(
    path: str | os.PathLike[str],
    x_col: str | None = None,
    y_col: str | None = None,
    z_col: str | None = None,
    gene_col: str | None = None,
    prior_col: str | None = None,
    weight_col: str | None = None,
) -> dict[str, Any]:
    """Load a Parquet or CSV transcript table into arrays ready for :func:`septum.segment`.

    Auto-detects standard Xenium, CosMx, and MERFISH column names when omitted.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Transcript file not found: {p}")

    import pandas as pd
    suf = p.suffix.lower()
    if suf == ".parquet":
        import pyarrow.parquet as pq
        df = pq.read_table(p).to_pandas()
    else:
        df = pd.read_csv(p)

    cols = set(df.columns)

    def pick(explicit, candidates, label, required=True):
        if explicit is not None:
            if explicit not in cols:
                raise ValueError(f"Requested {label} column '{explicit}' not in {sorted(cols)}")
            return explicit
        for c in candidates:
            if c in cols:
                return c
        if required:
            raise ValueError(f"Could not infer {label} column from {sorted(cols)}")
        return None

    xc = pick(x_col, ["x", "x_location", "global_x", "x_global_px"], "x")
    yc = pick(y_col, ["y", "y_location", "global_y", "y_global_px"], "y")
    zc = pick(z_col, ["z", "z_location", "global_z"], "z", required=False)
    gc = pick(gene_col, ["gene", "feature_name", "target", "gene_name"], "gene")
    pc = pick(prior_col, ["prior_cell_id", "nucleus_id"], "prior", required=False)
    wc = pick(weight_col, ["weight", "count", "umi"], "weight", required=False)

    g_str = _decode_str(df[gc]).values
    gene_names, gene_id = np.unique(g_str, return_inverse=True)

    prior = None
    if pc is not None:
        raw_p = df[pc]
        if np.issubdtype(raw_p.dtype, np.integer):
            prior = np.maximum(raw_p.values.astype(np.int64), 0)
        else:
            ps = _decode_str(raw_p).values
            un = np.isin(ps, ["", "0", "-1", "UNASSIGNED", "None", "nan"])
            prior = np.zeros(len(df), dtype=np.int64)
            if np.any(~un):
                _, inv = np.unique(ps[~un], return_inverse=True)
                prior[~un] = inv + 1
    elif "overlaps_nucleus" in cols and "cell_id" in cols:
        ov = df["overlaps_nucleus"].values == 1
        cs = _decode_str(df["cell_id"]).values
        un = (~ov) | np.isin(cs, ["", "0", "-1", "UNASSIGNED", "None", "nan"])
        prior = np.zeros(len(df), dtype=np.int64)
        if np.any(~un):
            _, inv = np.unique(cs[~un], return_inverse=True)
            prior[~un] = inv + 1

    weights = df[wc].values.astype(np.float64) if wc is not None else None
    return {
        "x": df[xc].values.astype(np.float64),
        "y": df[yc].values.astype(np.float64),
        "z": df[zc].values.astype(np.float64) if zc is not None else None,
        "gene_id": gene_id.astype(np.int32),
        "gene_names": [str(g) for g in gene_names],
        "prior_cell_id": prior,
        "weights": weights,
    }
