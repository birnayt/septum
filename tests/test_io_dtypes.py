from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from septum.io import load_transcripts


def test_load_transcripts_float_prior_unassigned_and_nan(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    # Float column without NaN: 0.0 and -1.0 must map to 0, never fake prior cells
    df_no_nan = pd.DataFrame({
        "x": [0.0, 1.0, 2.0, 3.0, 4.0],
        "y": [0.0, 1.0, 2.0, 3.0, 4.0],
        "gene": ["G0", "G1", "G0", "G1", "G0"],
        "prior_cell_id": [1.0, 2.0, 0.0, -1.0, 0.0],
    })
    p1 = tmp_path / "float_no_nan.csv"
    df_no_nan.to_csv(p1, index=False)
    d1 = load_transcripts(p1)
    assert np.array_equal(d1["prior_cell_id"], [1, 2, 0, 0, 0])

    # Float column with NaN (typical CSV with blank unassigned cells)
    df_nan = pd.DataFrame({
        "x": [0.0, 1.0, 2.0, 3.0, 4.0],
        "y": [0.0, 1.0, 2.0, 3.0, 4.0],
        "gene": ["G0", "G1", "G0", "G1", "G0"],
        "prior_cell_id": [10.0, 20.0, 0.0, -1.0, np.nan],
    })
    p2 = tmp_path / "float_nan.csv"
    df_nan.to_csv(p2, index=False)
    d2 = load_transcripts(p2)
    assert np.array_equal(d2["prior_cell_id"], [10, 20, 0, 0, 0])

    # Non-integer positive float prior must raise ValueError
    df_bad = pd.DataFrame({
        "x": [0.0, 1.0],
        "y": [0.0, 1.0],
        "gene": ["G0", "G1"],
        "prior_cell_id": [1.5, 2.0],
    })
    p3 = tmp_path / "float_bad.csv"
    df_bad.to_csv(p3, index=False)
    with pytest.raises(ValueError, match="non-integer"):
        load_transcripts(p3)


def test_load_transcripts_nullable_int64_and_uint64_overflow(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({
        "x": pd.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype="Float64"),
        "y": pd.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype="Float64"),
        "gene": ["G0", "G1", "G0", "G1", "G0"],
        "prior_cell_id": pd.array([5, 8, 0, pd.NA, -1], dtype="Int64"),
    })
    p = tmp_path / "nullable_int64.parquet"
    df.to_parquet(p, index=False)
    d = load_transcripts(p)
    assert np.array_equal(d["prior_cell_id"], [5, 8, 0, 0, 0])
    assert d["x"].dtype == np.float64 and d["y"].dtype == np.float64

    # Missing coordinate in nullable Float64 must raise ValueError immediately
    df_na_x = pd.DataFrame({
        "x": pd.array([0.0, pd.NA, 2.0], dtype="Float64"),
        "y": pd.array([0.0, 1.0, 2.0], dtype="Float64"),
        "gene": ["G0", "G1", "G0"],
    })
    p_na_x = tmp_path / "missing_x.parquet"
    df_na_x.to_parquet(p_na_x, index=False)
    with pytest.raises(ValueError, match="missing or non-finite"):
        load_transcripts(p_na_x)

    # uint64 prior exceeding int64 range must raise ValueError rather than wrapping
    df_u64 = pd.DataFrame({
        "x": [0.0, 1.0],
        "y": [0.0, 1.0],
        "gene": ["G0", "G1"],
        "prior_cell_id": np.array([1, (1 << 63) + 5], dtype=np.uint64),
    })
    p_u64 = tmp_path / "u64_overflow.parquet"
    df_u64.to_parquet(p_u64, index=False)
    with pytest.raises(ValueError, match="int64 range"):
        load_transcripts(p_u64)


def test_load_transcripts_bytes_categorical_bool_empty_and_overlaps(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    # Binary column with leading null and UNASSIGNED token
    tbl = pa.table({
        "x": pa.array([0.0, 1.0, 2.0, 3.0], type=pa.float64()),
        "y": pa.array([0.0, 1.0, 2.0, 3.0], type=pa.float64()),
        "gene": pa.array([b"G0", b"G1", b"G0", b"G1"], type=pa.binary()),
        "prior_cell_id": pa.array([None, b"UNASSIGNED", b"cellA", b"cellA"], type=pa.binary()),
    })
    p = tmp_path / "bytes_leading_null.parquet"
    pq.write_table(tbl, p)
    d = load_transcripts(p)
    pr = d["prior_cell_id"]
    assert pr[0] == 0 and pr[1] == 0 and pr[2] > 0 and pr[2] == pr[3]
    assert d["gene_names"] == ["G0", "G1"]

    # Dictionary-encoded binary (Categorical with bytes categories)
    tbl_cat = pa.table({
        "x": pa.array([0.0, 1.0, 2.0], type=pa.float64()),
        "y": pa.array([0.0, 1.0, 2.0], type=pa.float64()),
        "gene": pa.array([b"G0", b"G1", b"G0"], type=pa.binary()).dictionary_encode(),
        "prior_cell_id": pa.array([b"UNASSIGNED", b"cellA", None], type=pa.binary()).dictionary_encode(),
    })
    p_cat = tmp_path / "cat_bytes.parquet"
    pq.write_table(tbl_cat, p_cat)
    d_cat = load_transcripts(p_cat)
    assert d_cat["gene_names"] == ["G0", "G1"]
    assert d_cat["prior_cell_id"][0] == 0 and d_cat["prior_cell_id"][1] > 0 and d_cat["prior_cell_id"][2] == 0

    # Missing gene values must raise ValueError rather than crashing with TypeError
    tbl_bad = pa.table({
        "x": pa.array([0.0, 1.0, 2.0], type=pa.float64()),
        "y": pa.array([0.0, 1.0, 2.0], type=pa.float64()),
        "gene": pa.array(["G0", None, "G1"], type=pa.string()),
    })
    p_bad = tmp_path / "missing_gene.parquet"
    pq.write_table(tbl_bad, p_bad)
    with pytest.raises(ValueError, match="missing"):
        load_transcripts(p_bad)

    # Boolean prior column must raise ValueError rather than creating fake cell for "False"
    df_bool = pd.DataFrame({
        "x": [0.0, 1.0],
        "y": [0.0, 1.0],
        "gene": ["G0", "G1"],
        "prior_cell_id": [True, False],
    })
    p_bool = tmp_path / "bool_prior.parquet"
    df_bool.to_parquet(p_bool, index=False)
    with pytest.raises(ValueError, match="boolean"):
        load_transcripts(p_bool)

    # Empty CSV (header only) and all-null parquet prior
    p_empty = tmp_path / "empty.csv"
    p_empty.write_text("x,y,gene,prior_cell_id\n")
    d_empty = load_transcripts(p_empty)
    assert len(d_empty["x"]) == 0 and len(d_empty["prior_cell_id"]) == 0

    tbl_null_pr = pa.table({
        "x": pa.array([0.0, 1.0], type=pa.float64()),
        "y": pa.array([0.0, 1.0], type=pa.float64()),
        "gene": pa.array(["G0", "G1"], type=pa.string()),
        "prior_cell_id": pa.array([None, None], type=pa.binary()),
    })
    p_null_pr = tmp_path / "all_null_prior.parquet"
    pq.write_table(tbl_null_pr, p_null_pr)
    d_null_pr = load_transcripts(p_null_pr)
    assert np.array_equal(d_null_pr["prior_cell_id"], [0, 0])

    # overlaps_nucleus nullable boolean + float non-truncation (1.9 != 1.0)
    df_ov = pd.DataFrame({
        "x": [0.0, 1.0, 2.0],
        "y": [0.0, 1.0, 2.0],
        "gene": ["G0", "G1", "G0"],
        "overlaps_nucleus": pd.array([True, False, pd.NA], dtype="boolean"),
        "cell_id": ["cellA", "cellA", "cellB"],
    })
    p_ov = tmp_path / "ov_bool.parquet"
    df_ov.to_parquet(p_ov, index=False)
    d_ov = load_transcripts(p_ov)
    assert d_ov["prior_cell_id"][0] > 0 and d_ov["prior_cell_id"][1] == 0 and d_ov["prior_cell_id"][2] == 0
