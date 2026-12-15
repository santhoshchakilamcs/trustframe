"""Small numeric and formatting helpers shared across trustframe (no SciPy needed)."""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

_NORMAL = NormalDist()


def as_list(value) -> list:
    """A list of column names from a value that may be a single bare name: ``"region"`` -> ``["region"]``."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [value]
    return list(value)


def z_value(confidence: float) -> float:
    """Two-sided critical value of the standard normal for a confidence level."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return _NORMAL.inv_cdf(0.5 + confidence / 2)


def t_value(confidence: float, df: float) -> float:
    """Two-sided critical value of Student's t; falls back to the normal without SciPy."""
    try:
        from scipy import stats  # type: ignore

        return float(stats.t.ppf(0.5 + confidence / 2, df))
    except Exception:  # pragma: no cover - SciPy is optional
        return z_value(confidence)


def p_two_sided(z: float) -> float:
    if not math.isfinite(z):
        return 0.0 if abs(z) == math.inf else float("nan")
    return 2 * (1 - _NORMAL.cdf(abs(z)))


def auc_score(scores, y01) -> float:
    """Rank-based ROC AUC (Mann-Whitney), ties averaged. Returns nan if one class is absent."""
    s = pd.Series(np.asarray(scores, dtype=float))
    y = np.asarray(y01).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = s.rank(method="average").to_numpy()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(x, y) -> float:
    rx = pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def fmt_num(x, digits: int = 3, signed: bool = False) -> str:
    """Human-friendly number: 1234567 -> '1.23M', 0.012345 -> '0.0123'."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return ("+" if signed and x > 0 else "") + ("inf" if x > 0 else "-inf")
    sign = "+" if signed and x > 0 else ""
    ax = abs(x)
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if ax >= limit:
            return f"{sign}{x / limit:.{digits}g}{suffix}"
    if x == int(x):
        return f"{sign}{int(x):,}"
    return f"{sign}{x:.{max(digits, len(str(int(ax))))}g}"


def fmt_pct(x, digits: int = 1, signed: bool = False) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "nan"
    return f"{x * 100:{'+' if signed else ''}.{digits}f}%"


def fmt_p(p: float) -> str:
    """p-value for display: 'p<0.001' instead of 'p=0'."""
    if p != p:
        return "p=nan"
    return "p<0.001" if p < 0.001 else f"p={p:.3g}"
