import numpy as np
import pandas as pd
import pytest

import trustframe as tf


@pytest.fixture
def confounded():
    rng = np.random.default_rng(42)
    n = 4000
    age = rng.normal(40, 10, n)
    segment = rng.choice(["a", "b", "c"], n)
    p = 1 / (1 + np.exp(-(age - 40) / 8 - (segment == "c") * 0.8))
    t = (rng.random(n) < p).astype(int)
    y = 2.0 * t + 0.3 * age + 3 * (segment == "c") + rng.normal(0, 2, n)
    return pd.DataFrame({"t": t, "y": y, "age": age, "segment": segment})


def test_adjustment_recovers_effect(confounded):
    res = tf.estimate_effect(confounded, "t", "y", ["age", "segment"])
    naive = res.estimates.set_index("method").loc["naive difference", "estimate"]
    assert abs(naive - 2.0) > 1.0  # confounding biases the naive difference
    assert res.ci[0] < 2.0 < res.ci[1]
    for m in ["regression adjustment", "inverse propensity", "doubly robust (AIPW)"]:
        assert abs(res.estimates.set_index("method").loc[m, "estimate"] - 2.0) < 0.35
    assert (res.balance["smd_weighted"].abs() < res.balance["smd_raw"].abs() + 1e-9).all()
    assert res.e_value > 1
    s = res.summary()
    assert "no unmeasured confounding" in s and "AIPW" in s


def test_string_treatment_and_errors():
    df = pd.DataFrame({"t": ["no", "yes"] * 10, "y": np.arange(20.0)})
    res = tf.estimate_effect(df, "t", "y")
    assert res.n_treated == 10 and np.isclose(res.estimate, 1.0)
    with pytest.raises(ValueError):
        tf.estimate_effect(pd.DataFrame({"t": [1, 2, 3], "y": [1, 2, 3]}), "t", "y")


def test_diff_in_diff():
    rng = np.random.default_rng(1)
    rows = []
    for unit in range(200):
        g = unit < 100
        for period in range(6):
            post = period >= 3
            y = 10 + 2 * g + 0.5 * period + (3.0 if g and post else 0) + rng.normal(0, 1)
            rows.append({"unit": unit, "period": period, "treated": int(g), "post": int(post), "y": y})
    df = pd.DataFrame(rows)
    res = tf.diff_in_diff(df, "y", "treated", "post", unit="unit", time="period")
    assert res.ci[0] < 3.0 < res.ci[1]
    assert res.pretrend is not None and res.pretrend["p_value"] > 0.01
    assert "parallel trends" in res.summary()


def test_pretrend_violation_warns():
    rng = np.random.default_rng(2)
    rows = []
    for unit in range(100):
        g = unit < 50
        for period in range(6):
            rows.append({"unit": unit, "period": period, "treated": int(g), "post": int(period >= 3),
                         "y": (1.5 * period if g else 0) + rng.normal(0, 0.5)})
    res = tf.diff_in_diff(pd.DataFrame(rows), "y", "treated", "post", unit="unit", time="period")
    assert any("trending apart" in w for w in res.warnings)


def test_placebo(confounded):
    res = tf.placebo_test(confounded, "t", "y", ["age", "segment"], n_permutations=100)
    assert res.p_value < 0.05
    null = confounded.assign(y=np.random.default_rng(0).normal(size=len(confounded)))
    assert tf.placebo_test(null, "t", "y", n_permutations=100).p_value > 0.01
    assert "Placebo" in str(res)


def test_e_value():
    point, ci = tf.e_value(0.0, 1.0, (-0.1, 0.1))
    assert np.isclose(point, 1.0) and ci == 1.0


def test_rare_treatment_is_not_an_overlap_problem():
    rng = np.random.default_rng(7)
    n = 5000
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.02).astype(int)  # rare, unrelated to x: overlap is fine
    y = 1.0 * t + x + rng.normal(size=n)
    res = tf.estimate_effect(pd.DataFrame({"t": t, "y": y, "x": x}), "t", "y", ["x"])
    assert not any("overlap" in w for w in res.warnings), res.warnings


def test_no_overlap_warns():
    rng = np.random.default_rng(8)
    n = 2000
    x = rng.normal(size=n)
    t = (x + rng.normal(0, 0.05, n) > 0.8).astype(int)  # treatment almost determined by x
    y = t + x + rng.normal(size=n)
    res = tf.estimate_effect(pd.DataFrame({"t": t, "y": y, "x": x}), "t", "y", ["x"])
    assert any("overlap" in w or "weight" in w for w in res.warnings), res.warnings


def _timed(kind, seed=0):
    rng = np.random.default_rng(seed)
    n = 600
    d = pd.date_range("2025-01-01", periods=n)
    y = 3 * np.arange(n) / n + rng.normal(0, 0.3, n)
    if kind == "confounded":
        t = (np.arange(n) > 350).astype(int)
        t[rng.random(n) < 0.1] ^= 1
    else:
        t = rng.integers(0, 2, n)
        y = y + 0.5 * t
    return pd.DataFrame({"day": d, "t": t, "y": y, "wk": d.dayofweek})


def test_placebo_within_time_blocks_catches_timing():
    conf = _timed("confounded")
    assert tf.placebo_test(conf, "t", "y", ["wk"], n_permutations=200).p_value < 0.05  # shuffling is fooled
    r = tf.placebo_test(conf, "t", "y", ["wk"], n_permutations=200, time_col="day")
    assert r.p_value > 0.05 and "time trends could explain" in r.summary()
    ok = tf.placebo_test(_timed("randomized"), "t", "y", ["wk"], n_permutations=200, time_col="day")
    assert ok.p_value < 0.05


def test_estimate_effect_warns_when_treatment_lines_up_with_time():
    w = " ".join(tf.estimate_effect(_timed("confounded"), "t", "y", ["wk"]).warnings)
    assert "lines up with time" in w
    w2 = " ".join(tf.estimate_effect(_timed("randomized"), "t", "y", ["wk"]).warnings)
    assert "lines up with time" not in w2


def test_timing_warning_catches_a_middle_gap():
    n = 600
    d = pd.date_range("2025-01-01", periods=n)
    t = np.ones(n, int)
    t[250:350] = 0  # off for a stretch in the middle, on before and after
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"day": d, "t": t, "y": rng.normal(size=n), "wk": d.dayofweek})
    assert "lines up with time" in " ".join(tf.estimate_effect(df, "t", "y", ["wk"]).warnings)


def test_bare_string_for_confounders(confounded):
    res = tf.estimate_effect(confounded, "t", "y", confounders="age")  # used to raise KeyError ['a', 'g', 'e']
    assert res.confounders == ["age"] and len(res.balance) == 1
