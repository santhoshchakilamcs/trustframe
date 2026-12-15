import numpy as np
import pytest

import trustframe as tf


def test_intervals():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 2, 500)
    b = tf.bootstrap_ci(x, np.median, n_resamples=500)
    m = tf.mean_ci(x)
    assert b.contains(5) or abs(b.estimate - 5) < 0.3
    assert m.low < 5 < m.high
    est, lo, hi = m
    assert lo < est < hi
    p = tf.proportion_ci(0, 20)
    assert p.low == 0 and 0.1 < p.high < 0.2
    assert "CI" in str(p)


def test_metric_ci():
    y = np.array([0, 1] * 100)
    pred = y.copy()
    pred[:20] = 1 - pred[:20]
    iv = tf.metric_ci(y, pred, "accuracy", n_resamples=300)
    assert np.isclose(iv.estimate, 0.9) and iv.low < 0.9 < iv.high


def test_ppi_is_valid_and_tighter():
    rng = np.random.default_rng(3)
    N, n, covered, widths = 5000, 200, 0, []
    for rep in range(60):
        truth = rng.random(N + n) < 0.3
        flip = rng.random(N + n) < 0.15
        llm = np.where(flip, ~truth, truth).astype(float)
        llm[rng.random(N + n) < 0.05] = 1.0  # biased upward
        iv = tf.ppi_mean(truth[:n].astype(float), llm[:n], llm[n:])
        covered += iv.contains(truth.mean())
        widths.append((iv.width, iv.details["labels_only"].width))
    assert covered / 60 >= 0.85
    w = np.array(widths)
    assert (w[:, 0] < w[:, 1]).mean() > 0.8
    assert iv.details["effective_labeled_n"] > n


def test_agreement():
    a = ["x", "y", "x", "y", "x", "x"]
    assert tf.cohen_kappa(a, a) == 1.0
    assert tf.cohen_kappa(a, ["y", "x", "y", "x", "y", "y"]) < 0
    ratings = [["a", "a", "a"], ["b", "b", "b"], ["a", "b", "a"], ["b", "b", "a"]]
    assert 0 < tf.fleiss_kappa(ratings) < 1
    rep = tf.labeler_report(["pos", "neg", "pos", "neg"], ["pos", "pos", "pos", "neg"])
    assert np.isclose(rep.accuracy.estimate, 0.75) and "kappa" in str(rep)


def test_conformal_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(size=4000)
    pred = y + rng.normal(0, 0.5, 4000)
    lo, hi = tf.conformal_regression(y[:1000], pred[:1000], pred[1000:], alpha=0.1)
    cover = ((y[1000:] >= lo) & (y[1000:] <= hi)).mean()
    assert 0.88 < cover < 0.93

    k = 3
    labels = rng.integers(0, k, 3000)
    logits = rng.normal(size=(3000, k))
    logits[np.arange(3000), labels] += 1.5
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    sets = tf.conformal_classification(probs[:1000], labels[:1000], probs[1000:], alpha=0.1)
    assert sets[np.arange(2000), labels[1000:]].mean() >= 0.88


def test_sample_sizes():
    assert tf.sample_size_proportion(0.05) == 385
    assert tf.sample_size_mean(1, 10) == 385
    n = tf.sample_size_ab(0.10, 0.02)
    assert 3500 < n < 4200
    assert np.isclose(tf.minimum_detectable_effect(n, 0.10), 0.02, atol=0.003)
    with pytest.raises(ValueError):
        tf.sample_size_ab(0.99, 0.05)


def test_conformal_warns_when_test_data_differ():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 10, 1000)
    y = x + rng.normal(0, 1, 1000)
    with pytest.warns(tf.TrustWarning, match="outside the range"):
        tf.conformal_regression(y[:500], x[:500], x[500:] * 5)  # predictions far beyond the calibration set
    trend = np.linspace(1, 10, 500)  # errors grow tenfold across the calibration set
    with pytest.warns(tf.TrustWarning, match="first half"):
        tf.conformal_regression(x[:500] + rng.normal(0, 1, 500) * trend, x[:500], x[500:])


def test_conformal_quiet_on_exchangeable_data(recwarn):
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 2000)
    y = x + rng.normal(0, 1, 2000)
    tf.conformal_regression(y[:1000], x[:1000], x[1000:])
    assert not [w for w in recwarn if issubclass(w.category, tf.TrustWarning)]


def test_conformal_relative_keeps_coverage_when_errors_grow_with_level():
    rng = np.random.default_rng(1)
    x = rng.uniform(1, 100, 4000)
    y = x + rng.normal(0, 1, 4000) * 0.2 * x
    big = x[2000:] > 70
    lo, hi = tf.conformal_regression(y[:2000], x[:2000], x[2000:], alpha=0.1)
    plain = np.mean(((y[2000:] >= lo) & (y[2000:] <= hi))[big])
    lo, hi = tf.conformal_regression(y[:2000], x[:2000], x[2000:], alpha=0.1, relative=True)
    rel = np.mean(((y[2000:] >= lo) & (y[2000:] <= hi))[big])
    assert plain < 0.85 and rel >= 0.87


def test_compare_models_is_paired():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 3, 400)
    hard = rng.normal(0, 3, 400)  # shared row difficulty
    a = y + hard + rng.normal(0, 0.2, 400)
    b = y + 1.1 * hard + rng.normal(0, 0.2, 400)
    ia, ib = tf.metric_ci(y, a, "mae"), tf.metric_ci(y, b, "mae")
    assert ia.high > ib.low  # separate intervals overlap ...
    c = tf.compare_models(y, a, b, "mae", names=("small", "big"))
    assert c.winner == "small" and c.difference.high < 0  # ... the paired difference does not
    same = tf.compare_models(y, a, a + rng.normal(0, 0.01, 400), "mae")
    assert same.winner is None and "includes 0" in same.summary()
    with pytest.raises(ValueError):
        tf.compare_models(y, a, b, lambda t, p: 0.0)


def test_check_coverage_catches_shift_inside_the_range():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 2000)
    y = x + rng.normal(0, 1, 2000)
    xt = rng.uniform(0, 10, 2000)
    yt = xt + rng.normal(0, 4, 2000)  # same range, noisier: no warning is possible before labels arrive
    import warnings

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lo, hi = tf.conformal_regression(y, x, xt, alpha=0.1)
    assert not w
    with pytest.warns(tf.TrustWarning, match="both sides"):
        iv = tf.check_coverage(yt, lo, hi, target=0.9)
    assert iv.high < 0.9 and iv.details["n"] == 2000
    lo2, hi2 = tf.conformal_regression(y, x, x, alpha=0.1, warn=False)
    assert tf.check_coverage(y, lo2, hi2, target=0.9).contains(0.9)


def test_missing_labels_are_not_disagreements():
    assert tf.cohen_kappa([1, 1, 0, 0, np.nan, None], [1, 1, 0, 0, np.nan, None]) == 1.0
    assert tf.cohen_kappa([1, 0, 1, 0], [1, 0, 1, None]) == 1.0  # only one side missing is dropped too

    rep = tf.labeler_report([1, 1, 0, 0, np.nan], [1, 1, 0, 0, np.nan])
    assert rep.accuracy.estimate == 1.0 and rep.kappa == 1.0
    assert rep.n_compared == 4 and rep.n_unlabelled == 1
    assert "skipped" in str(rep)

    with pytest.raises(ValueError, match="both"):
        tf.cohen_kappa([1, np.nan], [np.nan, 1])
    with pytest.raises(ValueError, match="both"):
        tf.labeler_report([1, None], [None, 1])


def test_interval_inputs_are_validated():
    with pytest.raises(ValueError, match="successes"):
        tf.proportion_ci(15, 10)
    with pytest.raises(ValueError, match="successes"):
        tf.proportion_ci(-1, 10)
    with pytest.raises(ValueError, match="margin"):
        tf.sample_size_proportion(0)
    with pytest.raises(ValueError, match="margin"):
        tf.sample_size_mean(0, 10)
    with pytest.raises(ValueError, match="n_resamples"):
        tf.bootstrap_ci([1, 2, 3], n_resamples=0)
    with pytest.raises(ValueError, match="mde"):
        tf.sample_size_ab(0.1, 0)
    with pytest.raises(ValueError, match="n_per_group"):
        tf.minimum_detectable_effect(0, 0.1)


def test_bootstrap_takes_a_tuple_of_observations():
    iv = tf.bootstrap_ci((1, 2, 3, 4, 5))  # a plain tuple is data, not paired arrays
    assert iv.estimate == 3.0 and iv.low <= 3.0 <= iv.high


def test_labeler_abstentions_are_reported_not_hidden():
    # the labeler skips the 2 hard items but gets the other 8 right
    ref = [1, 0, 1, 0, 1, 0, 1, 0, 1, 1]
    llm = [1, 0, 1, 0, 1, 0, 1, 0, None, np.nan]
    rep = tf.labeler_report(ref, llm)
    assert rep.accuracy.estimate == 1.0  # on the items it answered
    assert rep.n_abstained == 2 and rep.n_compared == 8
    assert rep.accuracy_with_abstentions.estimate == 0.8  # abstentions counted as wrong
    assert "no label for 2 of 10" in str(rep)
    # a missing reference label is skipped and is not an abstention
    rep2 = tf.labeler_report([1, 0, None], [1, 0, 1])
    assert rep2.n_abstained == 0 and rep2.accuracy_with_abstentions is None and rep2.n_unlabelled == 1
