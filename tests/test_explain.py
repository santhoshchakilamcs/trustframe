import numpy as np
import pandas as pd
import pytest

import trustframe as tf


@pytest.fixture
def sales():
    rows = []
    for q in ["Q2", "Q3"]:
        for region in ["NA", "EU", "APAC"]:
            for channel in ["paid", "organic"]:
                rev = 100.0
                if q == "Q3" and region == "EU" and channel == "paid":
                    rev = 40.0  # the planted drop
                if q == "Q3" and region == "APAC":
                    rev = 105.0
                rows.append({"quarter": q, "region": region, "channel": channel, "revenue": rev})
    return pd.DataFrame(rows)


def test_sum_contributions_add_up(sales):
    exp = tf.explain_change(sales, "revenue", by=["region", "channel"], period_col="quarter", before="Q2", after="Q3")
    assert exp.before_value == 600 and exp.after_value == 550
    for dim in ["region", "channel"]:
        part = exp.segments[exp.segments["dimension"] == dim]
        assert np.isclose(part["contribution"].sum(), exp.delta)
    top = exp.top(1).iloc[0]
    assert (top["dimension"], top["segment"]) == ("region", "EU")
    assert [(s["dimension"], s["segment"]) for s in exp.path] == [("region", "EU"), ("channel", "paid")]
    text = str(exp)
    assert "EU" in text and "Drill-down" in text and "offset" in text


def test_ratio_rate_and_mix_add_up():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "week": ["w1"] * 400 + ["w2"] * 400,
            "device": (["mobile"] * 200 + ["desktop"] * 200) + (["mobile"] * 320 + ["desktop"] * 80),
        }
    )
    df["sessions"] = 1
    df["orders"] = np.where(df["device"] == "desktop", rng.random(800) < 0.10, rng.random(800) < 0.02).astype(int)
    exp = tf.explain_change(df, ("orders", "sessions"), by=["device"], period_col="week", before="w1", after="w2")
    assert exp.mode == "ratio"
    assert np.isclose(exp.segments["contribution"].sum(), exp.delta)
    assert np.allclose(exp.segments["rate_effect"] + exp.segments["mix_effect"], exp.segments["contribution"])
    assert "mix effect" in str(exp)


def test_mean_and_count_and_callable_periods(sales):
    exp = tf.explain_change(sales, "revenue", by=["region"], period_col="quarter", before="Q2", after=lambda s: s == "Q3", agg="mean")
    assert np.isclose(exp.after_value, 550 / 6)
    exp2 = tf.explain_change(sales, None, by=["region"], period_col="quarter", before=["Q2"], after=["Q3"], agg="count")
    assert exp2.delta == 0


def test_errors(sales):
    with pytest.raises(KeyError):
        tf.explain_change(sales, "revenue", by=["nope"], period_col="quarter", before="Q2", after="Q3")
    with pytest.raises(ValueError):
        tf.explain_change(sales, "revenue", by=["region"], period_col="quarter", before="Q1", after="Q3")


def test_mix_effect_sign_relative_to_average():
    # segment "low" has a below-average rate and gains share; per-segment rates do not change
    df = pd.DataFrame(
        {
            "p": ["a"] * 4 + ["b"] * 4,
            "seg": ["low", "high", "high", "high", "low", "low", "low", "high"],
            "num": [1, 9, 9, 9, 1, 1, 1, 9],
            "den": [10] * 8,
        }
    )
    exp = tf.explain_change(df, ("num", "den"), by=["seg"], period_col="p", before="a", after="b")
    seg = exp.segments.set_index("segment")
    assert exp.delta < 0
    assert np.allclose(seg["rate_effect"], 0)
    assert seg.loc["low", "mix_effect"] < 0 and seg.loc["high", "mix_effect"] < 0
    assert np.isclose(seg["contribution"].sum(), exp.delta)


def test_share_above_100_is_explained(sales):
    exp = tf.explain_change(sales, "revenue", by=["region"], period_col="quarter", before="Q2", after="Q3")
    assert "more than the whole change" in str(exp)


def test_custom_name(sales):
    exp = tf.explain_change(sales, "revenue", by=["region"], period_col="quarter", before="Q2", after="Q3", name="sales")
    assert str(exp).startswith("sales went from")
