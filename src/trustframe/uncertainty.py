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
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    rng = np.random.default_rng(seed)
    if isinstance(data, tuple) and any(np.ndim(a) > 0 for a in data):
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
    if not len(boots):
        raise ValueError("the statistic returned no finite value in any resample")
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
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n ({n}), got {successes}")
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


_HIGHER_IS_BETTER = {"accuracy": True, "auc": True, "mae": False, "rmse": False}


@dataclass
class ModelComparison:
    """Paired comparison of two models' metric on the same rows. ``difference`` is A minus B."""

    metric: str
    a: str
    b: str
    score_a: float
    score_b: float
    difference: Interval
    higher_is_better: bool

    @property
    def winner(self) -> Optional[str]:
        """The better model when the interval of the difference excludes 0, else None."""
        d = self.difference
        if d.low > 0:
            return self.a if self.higher_is_better else self.b
        if d.high < 0:
            return self.b if self.higher_is_better else self.a
        return None

    def summary(self) -> str:
        d = self.difference
        head = (
            f"{self.metric}: {self.a} {fmt_num(self.score_a)} vs {self.b} {fmt_num(self.score_b)}; "
            f"difference ({self.a} - {self.b}) {fmt_num(d.estimate, signed=True)} "
            f"({d.confidence:.0%} CI {fmt_num(d.low, signed=True)} to {fmt_num(d.high, signed=True)}, paired bootstrap)"
        )
        if self.winner:
            return head + f". {self.winner} is better on these rows."
        return head + ". The interval includes 0: these rows do not show either model is better."

    __str__ = summary


def compare_models(
    y_true: Sequence,
    pred_a: Sequence,
    pred_b: Sequence,
    metric: Union[str, Callable] = "mae",
    *,
    names: tuple = ("A", "B"),
    higher_is_better: Optional[bool] = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: Optional[int] = 0,
) -> ModelComparison:
    """Is model A really better than model B? A paired bootstrap of the metric difference.

    Both models are scored on the same resampled rows each time, so row-to-row
    difficulty cancels out. That is what makes this sharper than comparing two
    separate :func:`metric_ci` intervals, which can overlap even when one model wins
    on nearly every row. ``higher_is_better`` is inferred for the built-in metrics
    and needed for a callable.
    """
    fn = _METRICS[metric] if isinstance(metric, str) else metric
    name = metric if isinstance(metric, str) else getattr(metric, "__name__", "metric")
    if higher_is_better is None:
        if name not in _HIGHER_IS_BETTER:
            raise ValueError("pass higher_is_better= for a custom metric")
        higher_is_better = _HIGHER_IS_BETTER[name]
    y, a, b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("y_true, pred_a and pred_b must have the same length")
    diff = bootstrap_ci((y, a, b), lambda yy, aa, bb: fn(yy, aa) - fn(yy, bb),
                        n_resamples=n_resamples, confidence=confidence, seed=seed)
    diff.method = f"paired bootstrap ({name} difference)"
    return ModelComparison(name, names[0], names[1], float(fn(y, a)), float(fn(y, b)), diff, bool(higher_is_better))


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
    """Cohen's kappa between two labelers (chance-corrected agreement).

    Items either labeler left unlabelled (None, NaN) are dropped first: a missing label is unknown,
    not a disagreement.
    """
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("need two equal-length, non-empty label arrays")
    both = pd.notna(a) & pd.notna(b)
    a, b = a[both], b[both]
    if len(a) == 0:
        raise ValueError("no item has a label from both labelers")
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
    n_compared: int = 0
    n_unlabelled: int = 0
    n_abstained: int = 0
    accuracy_with_abstentions: Optional[Interval] = None

    def summary(self) -> str:
        lines = [
            f"Labeler accuracy vs reference: {self.accuracy}",
            f"Cohen's kappa: {self.kappa:.3f}",
        ]
        if self.n_abstained:
            judged = self.n_compared + self.n_abstained
            lines.append(
                f"The labeler gave no label for {self.n_abstained} of {judged} items that have a reference label; "
                f"counting those as wrong, accuracy is {self.accuracy_with_abstentions}"
            )
        n_no_ref = self.n_unlabelled - self.n_abstained
        if n_no_ref:
            lines.append(f"{n_no_ref} item(s) had no reference label and were skipped")
        lines.append("Per-class precision/recall:")
        lines += ["  " + ln for ln in self.per_class.round(3).to_string().splitlines()]
        lines.append("Label rates (reference vs labeler):")
        lines += ["  " + ln for ln in self.label_rate_shift.round(3).to_string().splitlines()]
        return "\n".join(lines)

    __str__ = summary


def labeler_report(reference: Sequence, labeler: Sequence, *, confidence: float = 0.95) -> LabelerReport:
    """Compare a labeler (e.g. an LLM) with reference labels on an audit sample.

    Items without a reference label are skipped: there is nothing to judge them against. Items
    the labeler left unlabelled (``None``/``NaN``) while the reference has a label are its
    abstentions: they are left out of ``accuracy`` and the per-class tables, counted in
    ``n_abstained``, and ``accuracy_with_abstentions`` scores them as wrong, so a labeler cannot
    look better by skipping the hard items. ``n_unlabelled`` is every item skipped for either reason.
    """
    r, l = pd.Series(np.asarray(reference, dtype=object)), pd.Series(np.asarray(labeler, dtype=object))
    if len(r) != len(l):
        raise ValueError("reference and labeler must have the same length")
    has_ref = r.notna().to_numpy()
    both = has_ref & l.notna().to_numpy()
    n_unlabelled = int((~both).sum())
    n_abstained = int((has_ref & ~both).sum())
    r, l = r[both].reset_index(drop=True), l[both].reset_index(drop=True)
    if not len(r):
        raise ValueError("no item has a label from both the reference and the labeler")
    correct = int((r == l).sum())
    acc = proportion_ci(correct, len(r), confidence=confidence)
    acc.method = "Wilson"
    acc_abst = None
    if n_abstained:
        acc_abst = proportion_ci(correct, len(r) + n_abstained, confidence=confidence)
        acc_abst.method = "Wilson"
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
    return LabelerReport(
        acc, cohen_kappa(r, l), cm, per, rates, n_compared=len(r), n_unlabelled=n_unlabelled,
        n_abstained=n_abstained, accuracy_with_abstentions=acc_abst,
    )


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
    relative: bool = False,
    warn: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Split-conformal prediction intervals: at least ``1-alpha`` of new points fall inside, for any model.

    ``y_cal``/``pred_cal`` come from a calibration set the model was not trained on.
    Returns ``(lower, upper)`` arrays for ``pred_test``.

    The guarantee assumes calibration and test points are exchangeable (drawn the same way). Time series,
    trends and forecasts of a regime the calibration set never saw break it, and coverage can then fall
    far short. With ``warn=True`` (default) a :class:`TrustWarning` is raised when the data show signs of
    this: test predictions outside the calibration range, or calibration errors that grow from the first
    half of the set to the second.

    **No warning does not mean the coverage holds.** Without test labels some shifts cannot be seen: if
    the test period is noisier than calibration but its predictions fall in the same range, coverage can
    drop well below target with no warning. Once the real values arrive, measure the coverage you got
    with :func:`check_coverage`.

    ``relative=True`` scales errors by the size of the prediction (interval ``p +/- q*|p|``), which keeps
    coverage when errors grow with the level, as they usually do for counts, sales and prices.
    """
    yc, pc = np.asarray(y_cal, float), np.asarray(pred_cal, float)
    p = np.asarray(pred_test, float)
    res = np.abs(yc - pc)
    if relative:
        floor = max(float(np.median(np.abs(pc))) * 1e-3, 1e-12)
        res = res / np.maximum(np.abs(pc), floor)
    q = _conformal_q(res, alpha)
    if warn:
        _warn_exchangeability(res, pc, p)
    if relative:
        w = q * np.maximum(np.abs(p), max(float(np.median(np.abs(pc))) * 1e-3, 1e-12))
        return p - w, p + w
    return p - q, p + q


def check_coverage(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    target: Optional[float] = None,
    *,
    confidence: float = 0.95,
) -> Interval:
    """Share of real values inside their intervals, with a Wilson interval.

    Use it once outcomes arrive for intervals made earlier (``conformal_regression``,
    a forecast's 80% band). With ``target`` (e.g. 0.9) a :class:`TrustWarning` is
    raised when the interval for the achieved coverage lies wholly below it.
    ``details`` holds the counts above and below the interval, which say whether the
    misses are one-sided (bias) or both (too narrow).
    """
    y, lo, hi = (np.asarray(a, float) for a in (y_true, lower, upper))
    if not (len(y) == len(lo) == len(hi)):
        raise ValueError("y_true, lower and upper must have the same length")
    ok = ~(np.isnan(y) | np.isnan(lo) | np.isnan(hi))
    y, lo, hi = y[ok], lo[ok], hi[ok]
    inside = (y >= lo) & (y <= hi)
    iv = proportion_ci(int(inside.sum()), len(y), confidence=confidence)
    iv.method = "coverage, Wilson"
    iv.details.update({"n": int(len(y)), "above": int((y > hi).sum()), "below": int((y < lo).sum()), "target": target})
    if target is not None and iv.high < target:
        import warnings

        from .trace import TrustWarning

        side = ("mostly above the intervals (forecasts too low)" if iv.details["above"] > 2 * iv.details["below"]
                else "mostly below the intervals (forecasts too high)" if iv.details["below"] > 2 * iv.details["above"]
                else "on both sides (intervals too narrow)")
        warnings.warn(
            f"coverage {iv.estimate:.0%} ({confidence:.0%} CI {iv.low:.0%} to {iv.high:.0%}) is below the {target:.0%} "
            f"target; misses are {side}", TrustWarning, stacklevel=2)
    return iv


def _warn_exchangeability(res: np.ndarray, pred_cal: np.ndarray, pred_test: np.ndarray) -> None:
    """Warn when the calibration set does not look like the test set (conformal coverage then breaks)."""
    import warnings

    from .trace import TrustWarning

    msgs = []
    if len(pred_cal) >= 10 and len(pred_test):
        lo, hi = np.min(pred_cal), np.max(pred_cal)
        span = hi - lo
        out = np.mean((pred_test < lo - 0.05 * span) | (pred_test > hi + 0.05 * span))
        if out > 0.1:
            msgs.append(
                f"{out:.0%} of test predictions fall outside the range of the calibration predictions "
                f"[{fmt_num(lo)}, {fmt_num(hi)}], so the calibration errors may not describe them"
            )
    n = len(res)
    if n >= 20:
        a, b = np.median(res[: n // 2]), np.median(res[n // 2:])
        if a > 0 and (b / a >= 2 or b / a <= 0.5):
            msgs.append(
                f"the typical calibration error changed {b / a:.1f}x from the first half of the calibration set to "
                "the second; if the rows are in time order, errors are drifting"
            )
    if msgs:
        warnings.warn(
            "conformal coverage may fall well short of the target: " + "; ".join(msgs)
            + ". The guarantee needs calibration and test points drawn the same way. Calibrate on data closer to "
            "the test period, or try relative=True if errors grow with the level.",
            TrustWarning,
            stacklevel=3,
        )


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
    if not margin > 0:
        raise ValueError(f"margin must be positive, got {margin}")
    if not 0 <= p <= 1:
        raise ValueError(f"p must be between 0 and 1, got {p}")
    z = z_value(confidence)
    return math.ceil(z**2 * p * (1 - p) / margin**2)


def sample_size_mean(margin: float, std: float, *, confidence: float = 0.95) -> int:
    """Observations needed to estimate a mean within +/- ``margin`` given the standard deviation."""
    if not margin > 0:
        raise ValueError(f"margin must be positive, got {margin}")
    if std < 0:
        raise ValueError(f"std must not be negative, got {std}")
    z = z_value(confidence)
    return math.ceil((z * std / margin) ** 2)


def sample_size_ab(p_baseline: float, mde: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-group sample size to detect an absolute lift ``mde`` over ``p_baseline`` (two-sided test)."""
    if not mde:
        raise ValueError("mde must not be 0")
    p1, p2 = p_baseline, p_baseline + mde
    if not (0 < p1 < 1 and 0 < p2 < 1):
        raise ValueError("baseline and baseline+mde must be within (0, 1)")
    za, zb = z_value(1 - alpha), z_value(2 * power - 1)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / mde**2)


def minimum_detectable_effect(n_per_group: int, p_baseline: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable with ``n_per_group`` per arm (normal approximation)."""
    if n_per_group < 1:
        raise ValueError(f"n_per_group must be at least 1, got {n_per_group}")
    if not 0 < p_baseline < 1:
        raise ValueError(f"p_baseline must be within (0, 1), got {p_baseline}")
    za, zb = z_value(1 - alpha), z_value(2 * power - 1)
    return (za + zb) * math.sqrt(2 * p_baseline * (1 - p_baseline) / n_per_group)
