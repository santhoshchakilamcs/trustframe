"""Uncertainty by default, for small, noisy or LLM-labelled data.

* :func:`bootstrap_ci`, :func:`mean_ci`, :func:`proportion_ci`, :func:`metric_ci` -
  put an interval on any number.
* :func:`ppi_mean` - prediction-powered inference: combine many cheap model/LLM
  labels with a few human labels and still get a *valid* confidence interval.
* :func:`labeler_report`, :func:`cohen_kappa`, :func:`fleiss_kappa` - how good
  is a labeler (human or LLM) compared with a reference?
* :func:`conformal_regression`, :func:`conformal_classification` -
  prediction intervals/sets with guaranteed coverage for any model.
* :func:`sample_size_proportion`, :func:`sample_size_mean`, :func:`sample_size_ab`,
  :func:`minimum_detectable_effect` - is there enough data?
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._util import auc_score, fmt_num, t_value, z_value

__all__ = [
    "Interval",
    "bootstrap_ci",
    "mean_ci",
    "proportion_ci",
    "metric_ci",
    "ppi_mean",
    "cohen_kappa",
    "fleiss_kappa",
    "labeler_report",
    "conformal_regression",
    "conformal_classification",
    "sample_size_proportion",
    "sample_size_mean",
    "sample_size_ab",
    "minimum_detectable_effect",
]


@dataclass
class Interval:
    """An estimate with a confidence interval. Unpacks as ``est, low, high = interval``."""

    estimate: float
    low: float
    high: float
    confidence: float = 0.95
    method: str = ""
    details: dict = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.high - self.low

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def __iter__(self):
        return iter((self.estimate, self.low, self.high))

    def __float__(self) -> float:
        return float(self.estimate)

    def __str__(self) -> str:
        m = f", {self.method}" if self.method else ""
        return f"{fmt_num(self.estimate)} ({self.confidence:.0%} CI {fmt_num(self.low)} to {fmt_num(self.high)}{m})"


# --------------------------------------------------------------------------- intervals


def bootstrap_ci(
    data: Any,
    statistic: Callable = np.mean,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    method: str = "percentile",
    seed: Optional[int] = 0,
) -> Interval:
    """Bootstrap confidence interval for any statistic.

    ``data`` may be an array, a DataFrame (rows are resampled and passed whole to
    ``statistic``) or a tuple of equal-length arrays resampled together
    (``statistic(*arrays)``), e.g. ``bootstrap_ci((y_true, y_pred), accuracy)``.
    ``method`` is ``"percentile"`` or ``"basic"``.
    """
    rng = np.random.default_rng(seed)
    if isinstance(data, tuple):
        arrays = [np.asarray(a) for a in data]
        n = len(arrays[0])
        if any(len(a) != n for a in arrays):
            raise ValueError("paired arrays must have equal length")
        stat = lambda ix: statistic(*[a[ix] for a in arrays])  # noqa: E731
    elif isinstance(data, pd.DataFrame):
        n = len(data)
        stat = lambda ix: statistic(data.iloc[ix])  # noqa: E731
    else:
        arr = np.asarray(data)
        n = len(arr)
        stat = lambda ix: statistic(arr[ix])  # noqa: E731
    if n < 2:
        raise ValueError("need at least two observations")
    est = float(stat(np.arange(n)))
    boots = np.array([float(stat(rng.integers(0, n, n))) for _ in range(n_resamples)])
    boots = boots[np.isfinite(boots)]
    a = (1 - confidence) / 2
    lo, hi = np.quantile(boots, [a, 1 - a])
    if method == "basic":
        lo, hi = 2 * est - hi, 2 * est - lo
    elif method != "percentile":
        raise ValueError("method must be 'percentile' or 'basic'")
    return Interval(est, float(lo), float(hi), confidence, f"bootstrap {method}", {"n": n, "n_resamples": len(boots)})


def mean_ci(x: Sequence[float], *, confidence: float = 0.95) -> Interval:
    """Student-t interval for a mean (normal if SciPy is unavailable)."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n < 2:
        raise ValueError("need at least two observations")
    m, se = a.mean(), a.std(ddof=1) / math.sqrt(n)
    t = t_value(confidence, n - 1)
    return Interval(float(m), float(m - t * se), float(m + t * se), confidence, "t", {"n": n, "se": float(se)})


def proportion_ci(successes: int, n: int, *, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a proportion (well behaved near 0 and 1 and for small n)."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = z_value(confidence)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    low = 0.0 if successes <= 0 else max(0.0, centre - half)    # exact at the edges (no floating-point residue)
    high = 1.0 if successes >= n else min(1.0, centre + half)
    return Interval(p, low, high, confidence, "Wilson", {"n": n})


def _mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def _acc(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


_METRICS = {"accuracy": _acc, "mae": _mae, "rmse": _rmse, "auc": lambda y, s: auc_score(s, y)}


def metric_ci(
    y_true: Sequence,
    y_pred: Sequence,
    metric: Union[str, Callable] = "accuracy",
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: Optional[int] = 0,
) -> Interval:
    """Bootstrap interval for a model metric (``"accuracy"``, ``"mae"``, ``"rmse"``, ``"auc"`` or a callable)."""
    fn = _METRICS[metric] if isinstance(metric, str) else metric
    iv = bootstrap_ci((np.asarray(y_true), np.asarray(y_pred)), fn, n_resamples=n_resamples, confidence=confidence, seed=seed)
    iv.method = f"paired bootstrap ({metric if isinstance(metric, str) else getattr(metric, '__name__', 'metric')})"
    return iv


# --------------------------------------------------------------------------- prediction-powered inference


def ppi_mean(
    y_labeled: Sequence[float],
    pred_labeled: Sequence[float],
    pred_unlabeled: Sequence[float],
    *,
    confidence: float = 0.95,
    tune: bool = True,
) -> Interval:
    """Prediction-powered estimate of a mean or proportion (Angelopoulos et al. 2023; PPI++ when ``tune``).

    You have a few items with a trusted label ``y_labeled`` (e.g. human-annotated)
    and model/LLM predictions for those items (``pred_labeled``) and for many
    more items (``pred_unlabeled``). The estimate uses all the predictions but
    corrects their bias with the labelled sample, so the interval stays valid
    however wrong the model is, and is narrower than using labels alone when
    the model is decent.

    ``details`` holds the labels-only interval and the effective number of
    labels the predictions were worth.
    """
    y = np.asarray(y_labeled, dtype=float)
    fl = np.asarray(pred_labeled, dtype=float)
    fu = np.asarray(pred_unlabeled, dtype=float)
    n, N = len(y), len(fu)
    if n != len(fl):
        raise ValueError("y_labeled and pred_labeled must have equal length")
    if n < 2 or N < 2:
        raise ValueError("need at least two labelled and two unlabelled items")
    if tune:
        var_f = np.var(fl, ddof=1)
        lam = float(np.cov(y, fl, ddof=1)[0, 1] / ((1 + n / N) * var_f)) if var_f > 0 else 0.0
        lam = min(max(lam, 0.0), 1.0)
    else:
        lam = 1.0
    est = lam * fu.mean() + (y - lam * fl).mean()
    var = lam**2 * np.var(fu, ddof=1) / N + np.var(y - lam * fl, ddof=1) / n
    se = math.sqrt(var)
    z = z_value(confidence)
    classical = mean_ci(y, confidence=confidence)
    classical_se = classical.details["se"]
    eff = n * (classical_se / se) ** 2 if se > 0 else float("inf")
    naive = float(fu.mean())
    return Interval(
        float(est),
        float(est - z * se),
        float(est + z * se),
        confidence,
        "prediction-powered" + ("++" if tune else ""),
        {
            "lambda": lam,
            "se": se,
            "n_labeled": n,
            "n_unlabeled": N,
            "labels_only": classical,
            "effective_labeled_n": float(eff),
            "predictions_only_estimate": naive,
            "prediction_bias": float((fl - y).mean()),
        },
    )


# --------------------------------------------------------------------------- labeler agreement


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa between two labelers (chance-corrected agreement)."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("need two equal-length, non-empty label arrays")
    cats = pd.unique(np.concatenate([a, b]))
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: Any) -> float:
    """Fleiss' kappa for several raters. ``ratings``: items x raters array of labels (same number of raters per item)."""
    R = pd.DataFrame(np.asarray(ratings, dtype=object))
    counts = R.apply(lambda row: row.value_counts(), axis=1).fillna(0).to_numpy(dtype=float)
    n_items, m = counts.shape[0], counts.sum(axis=1)
    if not np.all(m == m[0]) or m[0] < 2:
        raise ValueError("every item needs the same number (>=2) of ratings")
    k = m[0]
    p_j = counts.sum(axis=0) / (n_items * k)
    P_i = ((counts**2).sum(axis=1) - k) / (k * (k - 1))
    P_bar, P_e = P_i.mean(), (p_j**2).sum()
    return 1.0 if P_e == 1 else float((P_bar - P_e) / (1 - P_e))


@dataclass
class LabelerReport:
    accuracy: Interval
    kappa: float
    confusion: pd.DataFrame
    per_class: pd.DataFrame
    label_rate_shift: pd.DataFrame

    def summary(self) -> str:
        lines = [
            f"Labeler accuracy vs reference: {self.accuracy}",
            f"Cohen's kappa: {self.kappa:.3f}",
            "Per-class precision/recall:",
        ]
        lines += ["  " + ln for ln in self.per_class.round(3).to_string().splitlines()]
        lines.append("Label rates (reference vs labeler):")
        lines += ["  " + ln for ln in self.label_rate_shift.round(3).to_string().splitlines()]
        return "\n".join(lines)

    __str__ = summary


def labeler_report(reference: Sequence, labeler: Sequence, *, confidence: float = 0.95) -> LabelerReport:
    """Compare a labeler (e.g. an LLM) with reference labels on an audit sample."""
    r, l = pd.Series(np.asarray(reference, dtype=object)), pd.Series(np.asarray(labeler, dtype=object))
    correct = int((r == l).sum())
    acc = proportion_ci(correct, len(r), confidence=confidence)
    acc.method = "Wilson"
    cm = pd.crosstab(r.rename("reference"), l.rename("labeler"))
    cats = sorted(set(cm.index) | set(cm.columns), key=str)
    cm = cm.reindex(index=cats, columns=cats, fill_value=0)
    tp = np.diag(cm.to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = tp / cm.sum(axis=0).to_numpy()
        rec = tp / cm.sum(axis=1).to_numpy()
    per = pd.DataFrame({"precision": prec, "recall": rec, "support": cm.sum(axis=1).to_numpy()}, index=cats)
    rates = pd.DataFrame(
        {"reference": r.value_counts(normalize=True), "labeler": l.value_counts(normalize=True)}
    ).reindex(cats).fillna(0.0)
    rates["shift"] = rates["labeler"] - rates["reference"]
    return LabelerReport(acc, cohen_kappa(r, l), cm, per, rates)


# --------------------------------------------------------------------------- conformal prediction


def _conformal_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def conformal_regression(
    y_cal: Sequence[float],
    pred_cal: Sequence[float],
    pred_test: Sequence[float],
    *,
    alpha: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Split-conformal prediction intervals: at least ``1-alpha`` of new points fall inside, for any model.

    ``y_cal``/``pred_cal`` come from a calibration set the model was not trained on.
    Returns ``(lower, upper)`` arrays for ``pred_test``.
    """
    res = np.abs(np.asarray(y_cal, float) - np.asarray(pred_cal, float))
    q = _conformal_q(res, alpha)
    p = np.asarray(pred_test, float)
    return p - q, p + q


def conformal_classification(
    probs_cal: Any,
    y_cal: Sequence[int],
    probs_test: Any,
    *,
    alpha: float = 0.1,
) -> np.ndarray:
    """Split-conformal prediction sets for classifiers.

    ``probs_*`` are (n, n_classes) predicted probabilities, ``y_cal`` the true class
    indices. Returns a boolean (n_test, n_classes) matrix; row ``i`` is the set of
    plausible classes, which contains the true class with probability ``>= 1-alpha``.
    """
    pc = np.asarray(probs_cal, float)
    yc = np.asarray(y_cal, int)
    scores = 1 - pc[np.arange(len(yc)), yc]
    q = _conformal_q(scores, alpha)
    return np.asarray(probs_test, float) >= 1 - q


# --------------------------------------------------------------------------- sample sizes


def sample_size_proportion(margin: float, *, p: float = 0.5, confidence: float = 0.95) -> int:
    """Labels needed to estimate a proportion within +/- ``margin``."""
    z = z_value(confidence)
    return math.ceil(z**2 * p * (1 - p) / margin**2)


def sample_size_mean(margin: float, std: float, *, confidence: float = 0.95) -> int:
    """Observations needed to estimate a mean within +/- ``margin`` given the standard deviation."""
    z = z_value(confidence)
    return math.ceil((z * std / margin) ** 2)


def sample_size_ab(p_baseline: float, mde: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-group sample size to detect an absolute lift ``mde`` over ``p_baseline`` (two-sided test)."""
    p1, p2 = p_baseline, p_baseline + mde
    if not (0 < p1 < 1 and 0 < p2 < 1):
        raise ValueError("baseline and baseline+mde must be within (0, 1)")
    za, zb = z_value(1 - alpha), z_value(2 * power - 1)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / mde**2)


def minimum_detectable_effect(n_per_group: int, p_baseline: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable with ``n_per_group`` per arm (normal approximation)."""
    za, zb = z_value(1 - alpha), z_value(2 * power - 1)
    return (za + zb) * math.sqrt(2 * p_baseline * (1 - p_baseline) / n_per_group)
