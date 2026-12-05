"""Explain why a metric changed between two periods.

``explain_change`` answers "revenue dropped 12% in Q3, why?" the way an analyst
would: it splits the change across every dimension you give it, ranks the
segments that drove it, and drills down into the biggest driver.

Additive metrics (``agg="sum"`` or ``"count"``) are split exactly into
segment contributions. Averages and ratios (``agg="mean"`` or
``metric=("orders", "sessions")``) are split into a *rate* effect (the segment
itself got better or worse) and a *mix* effect (the segment's share of volume
changed); the two always add up to the total change.

    >>> exp = tf.explain_change(df, "revenue", by=["region", "channel"],
    ...                         period_col="quarter", before="Q2", after="Q3")
    >>> print(exp)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._util import fmt_num, fmt_pct

__all__ = ["explain_change", "ChangeExplanation"]

Metric = Union[str, tuple, None]


def _select(df: pd.DataFrame, col: str, value) -> pd.DataFrame:
    s = df[col]
    if callable(value):
        mask = value(s)
    elif isinstance(value, (list, tuple, set, frozenset, pd.Index, np.ndarray)):
        mask = s.isin(list(value))
    else:
        mask = s == value
    return df[np.asarray(mask, dtype=bool)]


class _Spec:
    def __init__(self, metric: Metric, agg: str):
        if isinstance(metric, tuple):
            if len(metric) != 2:
                raise ValueError("a ratio metric is a (numerator, denominator) tuple")
            self.mode, self.num, self.den = "ratio", metric[0], metric[1]
            self.name = f"{metric[0]}/{metric[1]}"
        elif agg == "count":
            self.mode, self.num, self.den, self.name = "additive", None, None, metric or "rows"
        elif agg == "sum":
            if metric is None:
                raise ValueError("metric is required for agg='sum'")
            self.mode, self.num, self.den, self.name = "additive", metric, None, metric
        elif agg == "mean":
            if metric is None:
                raise ValueError("metric is required for agg='mean'")
            self.mode, self.num, self.den, self.name = "ratio", metric, None, f"mean {metric}"
        else:
            raise ValueError("agg must be 'sum', 'count' or 'mean'")

    def parts(self, d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        num = pd.Series(1.0, index=d.index) if self.num is None else d[self.num].astype(float)
        den = pd.Series(1.0, index=d.index) if self.den is None else d[self.den].astype(float)
        return num, den

    def total(self, d: pd.DataFrame) -> float:
        num, den = self.parts(d)
        if self.mode == "additive":
            return float(num.sum())
        s = float(den.sum())
        return float(num.sum()) / s if s else float("nan")


def _decompose(d0: pd.DataFrame, d1: pd.DataFrame, dim: str, spec: _Spec) -> pd.DataFrame:
    def grouped(d):
        num, den = spec.parts(d)
        key = d[dim].astype(object).where(d[dim].notna(), "(missing)")
        return num.groupby(key).sum(), den.groupby(key).sum()

    n0, w0 = grouped(d0)
    n1, w1 = grouped(d1)
    idx = n0.index.union(n1.index)
    n0, n1 = n0.reindex(idx, fill_value=0.0), n1.reindex(idx, fill_value=0.0)
    if spec.mode == "additive":
        out = pd.DataFrame({"before": n0, "after": n1})
        out["contribution"] = n1 - n0
    else:
        w0, w1 = w0.reindex(idx, fill_value=0.0), w1.reindex(idx, fill_value=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            m0 = (n0 / w0).where(w0 != 0)
            m1 = (n1 / w1).where(w1 != 0)
        m0, m1 = m0.fillna(m1), m1.fillna(m0)
        m0, m1 = m0.fillna(0.0), m1.fillna(0.0)
        t0, t1 = float(w0.sum()), float(w1.sum())
        s0 = w0 / t0 if t0 else w0 * 0
        s1 = w1 / t1 if t1 else w1 * 0
        rate = (s0 + s1) / 2 * (m1 - m0)
        # Mix is measured against the overall average, so gaining share in a below-average segment
        # lowers the metric. Shares sum to 1 in both periods, so this leaves the total unchanged.
        overall = ((s0 * m0).sum() + (s1 * m1).sum()) / 2
        mix = (s1 - s0) * ((m0 + m1) / 2 - overall)
        out = pd.DataFrame(
            {"before": m0, "after": m1, "weight_before": s0, "weight_after": s1, "rate_effect": rate, "mix_effect": mix}
        )
        out["contribution"] = rate + mix
    out["change"] = out["after"] - out["before"]
    out.index.name = "segment"
    return out


@dataclass
class ChangeExplanation:
    """Result of :func:`explain_change`."""

    metric: str
    mode: str
    before_value: float
    after_value: float
    segments: pd.DataFrame
    dimensions: pd.DataFrame
    path: list = field(default_factory=list)

    @property
    def delta(self) -> float:
        return self.after_value - self.before_value

    @property
    def pct_change(self) -> float:
        return self.delta / abs(self.before_value) if self.before_value else float("nan")

    def top(self, n: int = 5) -> pd.DataFrame:
        """The ``n`` segments (across all dimensions) with the largest contribution to the change."""
        return self.segments.head(n)

    def to_frame(self) -> pd.DataFrame:
        return self.segments.copy()

    def summary(self) -> str:
        d = self.delta
        lines = [
            f"{self.metric} went from {fmt_num(self.before_value)} to {fmt_num(self.after_value)} "
            f"({fmt_num(d, signed=True)}, {fmt_pct(self.pct_change, signed=True)})."
        ]
        if d == 0 or self.segments.empty:
            return lines[0]
        same = self.segments[np.sign(self.segments["contribution"]) == np.sign(d)]
        if not same.empty:
            r = same.iloc[0]
            lines.append(
                f"Largest driver: {r['dimension']} = {r['segment']}, contributing {fmt_num(r['contribution'], signed=True)} "
                f"({fmt_pct(r['share_of_change'])} of the change)."
            )
            if r["share_of_change"] > 1.01:
                lines.append(
                    f"  That is more than the whole change: other segments moved the opposite way by "
                    f"{fmt_num(r['contribution'] - d, signed=True)} in total."
                )
            if self.mode == "ratio":
                lines.append(
                    f"  of which rate effect {fmt_num(r['rate_effect'], signed=True)} (the segment itself changed) "
                    f"and mix effect {fmt_num(r['mix_effect'], signed=True)} (its share of volume changed)."
                )
        opp = self.segments[np.sign(self.segments["contribution"]) == -np.sign(d)]
        if not opp.empty and abs(opp.iloc[0]["contribution"]) >= 0.1 * abs(d):
            r = opp.iloc[0]
            lines.append(
                f"Partly offset by {r['dimension']} = {r['segment']} ({fmt_num(r['contribution'], signed=True)})."
            )
        if self.path:
            steps = " -> ".join(f"{s['dimension']}={s['segment']}" for s in self.path)
            last = self.path[-1]
            lines.append(
                f"Drill-down: {steps} accounts for {fmt_num(last['contribution'], signed=True)} "
                f"({fmt_pct(last['share_of_total'])} of the total change)."
            )
        best = self.dimensions.iloc[0] if not self.dimensions.empty else None
        if best is not None:
            lines.append(
                f"Most concentrated dimension: {best['dimension']} (top segment explains {fmt_pct(best['top_share'])})."
            )
        return "\n".join(lines)

    __str__ = summary


def _rank_segments(tables: dict, delta: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, dims = [], []
    for dim, t in tables.items():
        t = t.reset_index()
        t.insert(0, "dimension", dim)
        t["share_of_change"] = t["contribution"] / delta if delta else np.nan
        rows.append(t)
        signed = t["contribution"] * (np.sign(delta) if delta else 1)
        top_i = signed.idxmax()
        dims.append(
            {
                "dimension": dim,
                "top_segment": t.loc[top_i, "segment"],
                "top_contribution": float(t.loc[top_i, "contribution"]),
                "top_share": float(t.loc[top_i, "contribution"] / delta) if delta else np.nan,
                "n_segments": len(t),
            }
        )
    seg = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not seg.empty:
        seg = seg.reindex(seg["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    dim_df = pd.DataFrame(dims)
    if not dim_df.empty:
        dim_df = dim_df.sort_values("top_share", ascending=False, na_position="last").reset_index(drop=True)
    return seg, dim_df


def _subset(d: pd.DataFrame, dim: str, seg) -> pd.DataFrame:
    if seg == "(missing)":
        return d[d[dim].isna()]
    return d[d[dim].astype(object) == seg]


def explain_change(
    df: pd.DataFrame,
    metric: Metric,
    by: Sequence[str],
    period_col: str,
    before: Any,
    after: Any,
    *,
    agg: str = "sum",
    max_depth: int = 2,
    min_share: float = 0.2,
    name: Optional[str] = None,
) -> ChangeExplanation:
    """Attribute the change in ``metric`` between two periods to segments of ``by``.

    Parameters
    ----------
    metric:
        Column to aggregate, or a ``(numerator, denominator)`` tuple for a ratio
        such as conversion rate. Use ``agg="count"`` with ``metric=None`` to
        explain a change in row counts.
    by:
        Dimension columns to search (region, channel, product...).
    period_col, before, after:
        Which rows are the baseline and comparison periods. ``before``/``after``
        can be a value, a list of values, or a function returning a boolean mask.
    agg:
        ``"sum"``, ``"count"`` or ``"mean"``.
    max_depth:
        How many levels to drill into the largest driver.
    min_share:
        Stop drilling when the next segment explains less than this share of its parent's change.
    name:
        How to call the metric in the summary, e.g. ``"obesity rate"`` or ``"revenue"``.
    """
    by = list(by)
    missing = [c for c in [period_col, *by] if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found: {missing}")
    spec = _Spec(metric, agg)
    d0, d1 = _select(df, period_col, before), _select(df, period_col, after)
    if d0.empty or d1.empty:
        raise ValueError("no rows for the 'before' or 'after' period")
    v0, v1 = spec.total(d0), spec.total(d1)
    delta = v1 - v0
    tables = {dim: _decompose(d0, d1, dim, spec) for dim in by}
    segments, dimensions = _rank_segments(tables, delta)

    path = []
    cur0, cur1, remaining, parent_change = d0, d1, list(by), delta
    for _ in range(max_depth):
        if not remaining or parent_change == 0:
            break
        best = None
        for dim in remaining:
            t = _decompose(cur0, cur1, dim, spec) if path else tables[dim]
            signed = t["contribution"] * np.sign(parent_change)
            seg = signed.idxmax()
            if best is None or signed[seg] > best[2]:
                best = (dim, seg, float(signed[seg]), float(t.loc[seg, "contribution"]))
        dim, seg, _, contrib = best
        share_parent = contrib / parent_change
        if share_parent < min_share:
            break
        path.append(
            {
                "dimension": dim,
                "segment": seg,
                "contribution": contrib,
                "share_of_parent": share_parent,
                "share_of_total": contrib / delta if delta else float("nan"),
            }
        )
        cur0, cur1 = _subset(cur0, dim, seg), _subset(cur1, dim, seg)
        remaining.remove(dim)
        parent_change = contrib
        if spec.mode == "ratio":
            break  # contributions of a ratio are not additive inside a sub-segment's own ratio; stop at one level
    return ChangeExplanation(name or spec.name, spec.mode, v0, v1, segments, dimensions, path)
