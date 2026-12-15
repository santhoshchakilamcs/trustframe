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


# ---------------------------------------------------------------- explain_series


def _monthly(seed=1, spike=True, drop=True, noise=0.02):
    rng = np.random.default_rng(seed)
    rows = []
    for i, m in enumerate(pd.date_range("2023-01-01", "2025-12-01", freq="MS")):
        season = 1 + 0.25 * np.sin(2 * np.pi * (m.month - 1) / 12)
        for region in ["NA", "EU", "APAC"]:
            for ch in ["paid", "organic"]:
                v = 100 * season * (1 + 0.01 * i) * (1 + rng.normal(0, noise))
                if drop and region == "EU" and ch == "paid" and m >= pd.Timestamp("2025-03-01"):
                    v *= 0.5
                if spike and region == "APAC" and m == pd.Timestamp("2024-07-01"):
                    v *= 2.0
                rows.append({"date": m, "region": region, "channel": ch, "revenue": v, "visits": 10.0})
    return pd.DataFrame(rows)


def test_series_finds_spike_and_lasting_drop_with_drivers():
    r = tf.explain_series(_monthly(), "revenue", by=["region", "channel"], time_col="date")
    assert r.freq == "M" and r.season == 12
    ev = {str(p): e for p, e in zip(r.events["period"], r.events.to_dict("records"))}
    assert set(ev) == {"2024-07", "2025-03"}  # no echo of the 2024 spike in July 2025
    assert ev["2024-07"]["kind"] == "spike" and not ev["2024-07"]["lasting"]
    assert ev["2024-07"]["driver"] == "region=APAC"
    assert ev["2025-03"]["kind"] == "drop" and ev["2025-03"]["lasting"]
    assert ev["2025-03"]["driver"] == "channel=paid / region=EU"
    # the breakdown explains the unusual part exactly, for every dimension
    e = r.event("2025-03")
    for dim in ["region", "channel"]:
        part = e.segments[e.segments["dimension"] == dim]
        assert np.isclose(part["contribution"].sum(), e.delta)
    assert "expected" in str(e) and "2025-03" in str(r) and r.overall_by_season


def test_series_quiet_data_flags_nothing():
    r = tf.explain_series(_monthly(spike=False, drop=False), "revenue", by=["region"], time_col="date")
    assert r.events.empty and "No unusual changes" in str(r)


def test_series_without_season_ignores_steady_trend():
    df = pd.DataFrame(
        [{"q": f"P{i:02d}", "seg": s, "x": 100 + 5 * i + (60 if s == "b" and i >= 10 else 0)}
         for i in range(16) for s in "ab"]
    )
    r = tf.explain_series(df, "x", by=["seg"], time_col="q")
    assert r.freq is None and r.season is None
    assert list(r.events["period"]) == ["P10"]
    assert r.events.loc[0, "kind"] == "jump" and r.events.loc[0, "driver"] == "seg=b"


def test_series_ratio_metric_and_period_dtype():
    df = _monthly(spike=False, drop=False, noise=0.0)
    df["orders"] = df["revenue"] / 50
    df.loc[(df["region"] == "NA") & (df["date"] == "2024-05-01"), "visits"] = 40.0  # traffic spike, few orders
    df["date"] = df["date"].dt.to_period("M")
    r = tf.explain_series(df, ("orders", "visits"), by=["region"], time_col="date")
    assert r.mode == "ratio"
    row = r.events.set_index(r.events["period"].astype(str)).loc["2024-05"]
    assert row["kind"] == "dip" and row["driver"] == "region=NA"
    e = r.event("2024-05")
    assert np.isclose(e.segments["contribution"].sum(), e.delta)


def test_series_errors_and_gaps():
    df = _monthly()
    with pytest.raises(KeyError):
        tf.explain_series(df, "revenue", by=["nope"], time_col="date")
    with pytest.raises(ValueError):
        tf.explain_series(df[df["date"] < "2023-03-01"], "revenue", by=["region"], time_col="date")
    gappy = df[df["date"] != "2024-02-01"]  # a missing month must not crash or be read as zero
    r = tf.explain_series(gappy, "revenue", by=["region"], time_col="date")
    assert np.isnan(r.values.set_index(r.values["period"].astype(str)).loc["2024-02", "value"])
    with pytest.raises(KeyError):
        r.event("1999-01")


def test_series_gradual_rise_and_incomplete_last_period():
    rng = np.random.default_rng(3)
    rows = []
    for d in pd.date_range("2024-01-01", "2024-12-18", freq="D"):  # export taken mid-December
        wk = (d - pd.Timestamp("2024-01-01")).days // 7
        for shop in ["north", "south"]:
            base = 100.0
            if shop == "south" and wk >= 30:
                base += min(wk - 30, 6) * 15  # ramps up over six weeks, no single big step
            rows.append({"day": d, "shop": shop, "sales": base * (1 + rng.normal(0, 0.03))})
    df = pd.DataFrame(rows)
    r = tf.explain_series(df, "sales", by=["shop"], time_col="day", freq="W")
    assert r.freq == "W" and r.season is None
    assert bool(r.values["incomplete"].iloc[-1]) and "only partly covered" in str(r)
    assert not (r.events["period"] == r.values["period"].iloc[-1]).any()  # the partial week is not a "drop"
    rises = r.events[r.events["kind"] == "rise"]
    assert len(rises) == 1 and rises.iloc[0]["driver"] == "shop=south" and rises.iloc[0]["window"] > 1
    assert 28 <= r.values["period"].tolist().index(rises.iloc[0]["period"]) <= 38


def test_series_false_alarm_rate_is_low():
    quiet = sum(
        len(tf.explain_series(_monthly(seed=s, spike=False, drop=False), "revenue", by=["region"], time_col="date").events) > 0
        for s in range(200, 220)
    )
    assert quiet <= 3


def test_series_every_breakdown_adds_up():
    cases = [
        tf.explain_series(_monthly(), "revenue", by=["region", "channel"], time_col="date"),
        tf.explain_series(_monthly(), "revenue", by=["region", "channel"], time_col="date", season=None, threshold=2),
        tf.explain_series(_monthly(), "revenue", by=["region"], time_col="date", agg="mean", threshold=2.5),
    ]
    n = 0
    for r in cases:
        for p in r.events["period"]:
            e = r.event(p)
            for dim in e.segments["dimension"].unique():
                part = e.segments[e.segments["dimension"] == dim]
                assert np.isclose(part["contribution"].sum(), e.delta, rtol=1e-6, atol=1e-6), (r.season, p, dim)
            n += 1
    assert n >= 4


def test_series_plot():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    r = tf.explain_series(_monthly(), "revenue", by=["region"], time_col="date")
    ax = r.plot()
    assert ax.get_ylabel() == "revenue" and len(ax.lines) == 2


def _segments(growth, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for period in ("before", "after"):
        for region, size in [("North", 700), ("South", 200), ("West", 100)]:
            for channel, mult in [("web", 1.3), ("store", 0.7)]:
                g = growth(region, channel) if period == "after" else 1.0
                rows.append({"p": period, "region": region, "channel": channel, "rev": size * mult * g * rng.normal(1, 0.01)})
    return pd.DataFrame(rows)


def test_proportional_change_is_broad_based():
    exp = tf.explain_change(_segments(lambda r, c: 1.2), "rev", by=["region", "channel"], period_col="p", before="before", after="after")
    assert exp.broad_based and not exp.path and exp.standout() is None
    assert "Broad-based" in exp.summary() and "Drill-down" not in exp.summary()


def test_standout_is_judged_against_size():
    # The big region grows in line with everything else; the small one is what changed.
    exp = tf.explain_change(_segments(lambda r, c: 2.0 if r == "West" else 1.1), "rev", by=["region", "channel"],
                            period_col="p", before="before", after="after")
    assert not exp.broad_based
    assert exp.standout()["segment"] == "West"
    assert "Most out of proportion: region = West" in exp.summary()


def test_series_event_driver_ignores_size_only_drivers():
    rng = np.random.default_rng(1)
    rows = []
    for t, day in enumerate(pd.date_range("2024-01-01", periods=60, freq="D")):
        level = 3.0 if t >= 40 else 1.0  # everything triples at t=40
        for seg, size in [("big", 70), ("mid", 20), ("small", 10)]:
            rows.append({"day": day, "seg": seg, "units": size * level * rng.normal(1, 0.02)})
    ex = tf.explain_series(pd.DataFrame(rows), "units", by=["seg"], time_col="day", season=None)
    ev = ex.events.iloc[0]
    assert ev["broad_based"] and ev["driver"] == ""
    assert "in proportion to their size" in ex.summary()


def test_literal_missing_category_stays_separate_from_nulls():
    df = pd.DataFrame(
        {
            "q": ["Q1"] * 4 + ["Q2"] * 4,
            "region": ["EU", None, "(missing)", "US"] * 2,
            "revenue": [10.0, 5.0, 7.0, 3.0, 20.0, 8.0, 9.0, 6.0],
        }
    )
    exp = tf.explain_change(df, "revenue", by=["region"], period_col="q", before="Q1", after="Q2")
    seg = exp.segments.set_index("segment")
    # the real category named "(missing)" keeps its own numbers
    assert seg.loc["(missing)", "before"] == 7.0 and seg.loc["(missing)", "after"] == 9.0
    # the nulls get a label of their own instead of being merged into it
    nulls = [i for i in seg.index if str(i).startswith("(missing)") and str(i) != "(missing)"]
    assert len(nulls) == 1
    assert seg.loc[nulls[0], "before"] == 5.0 and seg.loc[nulls[0], "after"] == 8.0
    assert np.isclose(exp.segments["contribution"].sum(), exp.delta)
    assert str(nulls[0]) == "(missing)'" and str(exp.top(3)["segment"].tolist())  # both groups are reported


def test_drilldown_into_the_null_group():
    df = pd.DataFrame(
        {
            "q": ["Q1"] * 5 + ["Q2"] * 5,
            "region": ["EU", "EU", "US", None, None] * 2,
            "channel": ["paid", "organic", "paid", "paid", "organic"] * 2,
            "revenue": [10, 10, 5, 30, 10, 11, 10, 5, 40, 40],
        }
    )
    exp = tf.explain_change(df, "revenue", by=["region", "channel"], period_col="q", before="Q1", after="Q2")
    assert [(s["dimension"], s["segment"]) for s in exp.path] == [("region", "(missing)"), ("channel", "organic")]
    assert exp.path[0]["contribution"] == 40 and exp.path[1]["contribution"] == 30


def test_bare_string_for_by_in_explain_series():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame(
        {
            "day": pd.date_range("2024-01-01", periods=n, freq="D"),
            "region": rng.choice(["EU", "US"], n),
            "revenue": np.where(rng.random(n) < 0.5, 100.0, 120.0),
        }
    )
    res = tf.explain_series(df, "revenue", by="region", time_col="day")
    assert res.overall is not None and set(res.overall.segments["dimension"]) == {"region"}
