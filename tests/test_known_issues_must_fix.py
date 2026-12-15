"""Known issues 1-3 (confident wrong answers), planned for 0.2.3.

Every test here fails on 0.2.2 and should pass once its fix lands.
"""
import numpy as np
import pandas as pd
import pytest

import trustframe as tf


# --------------------------------------------------------------------------- 1. explain_series: partial end periods


def _taxi_totals(df):
    return tf.explain_series(df, "total", by=["payment"], time_col="pickup")


def test_explain_series_ignores_a_single_ride_first_day(taxis):
    """One $6.30 ride at 23:29 on Feb 28 must not change the answer for March.

    0.2.2 reports +11.2% and four "drops" against expected values in the millions; without the
    row it reports -5.7% and no unusual changes.
    """
    march = taxis[taxis["pickup"] >= "2019-03-01"]
    assert len(taxis) - len(march) == 1

    full, trimmed = _taxi_totals(taxis), _taxi_totals(march)

    assert trimmed.overall.pct_change == pytest.approx(-0.057, abs=0.001)
    assert full.overall.pct_change == pytest.approx(trimmed.overall.pct_change, abs=0.001)
    assert full.events.empty, full.summary()


def test_explain_series_marks_a_sparse_first_period_incomplete(taxis):
    """Feb 28 has 1 ride against a median of about 209 per day: under 20% of the median is partial."""
    full = _taxi_totals(taxis)
    first = full.values.iloc[0]
    assert str(first["period"]) == "2019-02-28"
    assert bool(first["incomplete"])


def test_explain_series_growth_scaling_survives_a_near_zero_baseline():
    """A first day with a full row count but a near-zero total must not blow up the seasonal scaling.

    The row-count rule does not apply here (every day has 50 rows), so this checks the guard on
    the growth factor itself. 0.2.2 expects about 2 million against values near 1,000 and flags
    four weekly "drops".
    """
    rng = np.random.default_rng(0)
    rows = []
    for i, day in enumerate(pd.date_range("2024-01-01", periods=35, freq="D")):
        for k in range(50):
            rows.append({
                "t": day + pd.Timedelta(minutes=25 * k),
                "seg": "ab"[k % 2],
                "v": 0.01 if i == 0 else rng.normal(20, 2),
            })
    res = tf.explain_series(pd.DataFrame(rows), "v", by=["seg"], time_col="t")

    assert res.values["expected"].abs().max() < 10 * res.values["value"].abs().max()
    assert res.events.empty, res.summary()


# --------------------------------------------------------------------------- 2. verify_text: facts that share a word


def _claim(text, facts):
    res = tf.verify_text(text, facts)
    assert len(res.claims) == 1, res.claims
    return res.claims[0]


@pytest.mark.parametrize(
    "text, facts",
    [
        ("Male survival was 74%.", {"male_survival": 0.189, "female_survival": 0.742}),
        ("EU revenue was 340.", {"eu_revenue": 120, "us_revenue": 340}),
    ],
    ids=["male-vs-female-survival", "eu-vs-us-revenue"],
)
def test_verify_text_does_not_borrow_a_sibling_facts_number(text, facts):
    """A word every candidate shares ("survival", "revenue") names none of them; the best match decides."""
    claim = _claim(text, facts)
    assert not claim["supported"], claim


# --------------------------------------------------------------------------- 3. verify_text: change-type facts


@pytest.mark.parametrize("text", ["Revenue grew 12%.", "Revenue was up 12%."])
def test_verify_text_direction_word_matches_a_growth_fact(text):
    """With a direction word, "Revenue ..." may match a change-type fact (growth, change, delta, pct)."""
    claim = _claim(text, {"revenue": 1000, "growth": 0.12})
    assert claim["supported"], claim
    assert claim["fact"] == "growth"


def test_verify_text_fell_does_not_match_positive_growth():
    """A positive growth fact means it went up, so "fell 12%" is wrong."""
    claim = _claim("Revenue fell 12%.", {"revenue_growth": 0.12})
    assert not claim["supported"], claim
