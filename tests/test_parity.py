import numpy as np
import pandas as pd
import pytest

import trustframe as tf


def test_compare_tolerant_and_order_free():
    a = pd.DataFrame({"k": ["x", "y", "z"], "v": [0.1 + 0.2, 1.0, np.nan]})
    b = pd.DataFrame({"k": ["z", "x", "y"], "v": [None, 0.3, 1.0]})
    assert tf.compare(a, b)
    assert tf.compare(a, b, keys=["k"])


def test_compare_reports_differences():
    a = pd.DataFrame({"k": [1, 2, 3, 4], "v": [1.0, 2.0, 3.0, None], "s": ["a", "", "c", "d"]})
    b = pd.DataFrame({"k": [1, 2, 3, 5], "v": [1.0, 2.5, 3.0, 4.0], "s": ["a", None, "c", "d"]})
    rep = tf.compare(a, b, keys=["k"], names=("pandas", "sql"))
    assert not rep
    text = str(rep)
    assert "only in pandas" in text and "only in sql" in text
    assert rep.column_mismatches == {"v": 1}
    assert rep.null_mismatches == {"s": 1}
    assert "empty string" in text
    with pytest.raises(AssertionError):
        rep.assert_equal()


def test_compare_columns_and_rows():
    rep = tf.compare(pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"a": [1, 2, 3], "b": [0, 0, 0]}))
    assert any("row counts" in i for i in rep.issues) and any("columns only in right" in i for i in rep.issues)


def test_check_parity_pandas_vs_polars():
    pl = pytest.importorskip("polars")
    df = pd.DataFrame({"region": ["a", "b", "a", "c"], "rev": [1.0, 2.0, 3.0, None]})
    res = tf.check_parity(
        df,
        {
            "pandas": lambda d: d.groupby("region", as_index=False)["rev"].sum(),
            "polars": ("polars", lambda d: d.group_by("region").agg(pl.col("rev").sum())),
            "polars_mean": ("polars", lambda d: d.group_by("region").agg(pl.col("rev").mean())),
        },
        keys=["region"],
    )
    assert res.reports["polars"].equal
    assert not res.reports["polars_mean"].equal
    assert not res.all_equal
    assert "DIFFERS" in str(res)


def test_sql_backend():
    pytest.importorskip("duckdb")
    df = pd.DataFrame({"g": ["a", "a", "b"], "x": [1, 2, 3]})
    res = tf.check_parity(df, {"pandas": lambda d: d.groupby("g", as_index=False)["x"].sum(),
                               "duckdb": "SELECT g, SUM(x) AS x FROM df GROUP BY g"}, keys=["g"])
    res.assert_all_equal()
