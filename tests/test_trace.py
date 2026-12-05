import warnings

import numpy as np
import pandas as pd
import pytest

import trustframe as tf


@pytest.fixture
def orders():
    return pd.DataFrame({"order_id": range(6), "customer_id": [1, 1, 2, 3, 3, 4], "amount": [10, 20, 30, 40, 50, 60]})


def test_fanout_join_warns(orders):
    tags = pd.DataFrame({"customer_id": [1, 1, 2, 3, 4], "tag": ["a", "b", "c", "d", "e"]})
    with pytest.warns(tf.TrustWarning, match="increased rows"):
        with tf.audit() as log:
            out = orders.merge(tags, on="customer_id")
    assert len(out) == 8
    ev = log.events[0]
    assert ev.op == "merge" and ev.rows_in == 6 and ev.rows_out == 8
    assert "double-counted" in ev.warnings[0]
    assert ev.location.startswith("test_trace.py")


def test_clean_join_is_quiet(orders):
    cust = pd.DataFrame({"customer_id": [1, 2, 3, 4], "name": list("wxyz")})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tf.audit() as log:
            pd.merge(orders, cust, on="customer_id", how="left")
    assert log.ok and len(log) == 1


def test_key_format_hint():
    left = pd.DataFrame({"k": ["A ", "b", "C", "d"], "v": range(4)})
    right = pd.DataFrame({"k": ["a", "B", "c", "D"], "w": range(4)})
    with tf.audit(warn=False) as log:
        left.merge(right, on="k", how="inner")
    text = " ".join(log.warnings)
    assert "dropped 100%" in text and "lowercasing" in text


def test_dropna_and_empty_filter_hint():
    df = pd.DataFrame({"status": ["active", "active", "closed", None, None], "x": [1, None, None, 4, 5]})
    with tf.audit(warn=False) as log:
        df.dropna()
        df.query("status == 'Active'")
        df[df["x"] > 100]
    ops = [e.op for e in log]
    assert ops == ["dropna", "query", "filter"]
    assert "dropna removed" in log.events[0].warnings[0]
    assert "'active'" in log.events[1].warnings[0]
    assert "0 rows" in log.events[2].warnings[0]


def test_concat_mismatched_columns():
    a = pd.DataFrame({"x": [1, 2], "y": [1, 2]})
    b = pd.DataFrame({"x": [3], "z": [9]})
    with tf.audit(warn=False) as log:
        pd.concat([a, b])
    assert "different columns" in log.events[0].warnings[0]


def test_strict_raises(orders):
    tags = pd.DataFrame({"customer_id": [1, 1], "tag": ["a", "b"]})
    with pytest.raises(tf.TrustError):
        with tf.audit(strict=True):
            orders.merge(tags, on="customer_id", how="left")


def test_patches_are_removed(orders):
    original = pd.DataFrame.merge
    with tf.audit(warn=False):
        assert pd.DataFrame.merge is not original
    assert pd.DataFrame.merge is original
    assert pd.merge.__name__ == "merge" and not hasattr(pd.merge, "__trustframe_wrapped__")


def test_internal_pandas_calls_not_logged(orders):
    with tf.audit(warn=False) as log:
        orders.groupby("customer_id")["amount"].sum()
        orders.describe()
    assert len(log) == 0


def test_audited_decorator(orders):
    @tf.audited(warn=False)
    def pipeline(df):
        return df.dropna().drop_duplicates()

    pipeline(orders)
    assert [e.op for e in pipeline.last_audit] == ["dropna", "drop_duplicates"]


def test_check_join():
    left = pd.DataFrame({"id": [1, 2, 3, np.nan]})
    right = pd.DataFrame({"id": [1, 1, 2, np.nan]})
    jc = tf.check_join(left, right, on="id")
    assert jc.relationship == "1:many"
    assert jc.inner_rows == len(left.merge(right, on="id"))
    assert jc.left_join_rows == len(left.merge(right, on="id", how="left"))
    assert jc.null_keys
    assert "1:many" in str(jc)


def test_log_frame_and_summary(orders):
    with tf.audit(warn=False) as log:
        orders.dropna()
    assert list(log.to_frame().columns)[:3] == ["op", "rows_in", "rows_out"]
    assert "dropna" in log.summary()
