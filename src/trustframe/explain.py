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

from ._util import as_list, fmt_num, fmt_pct

__all__ = ["explain_change", "ChangeExplanation", "explain_series", "SeriesExplanation"]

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


_MISSING_LABEL = "(missing)"


def _missing_label(*frames: pd.DataFrame, dim: str) -> str:
    """A label for the group of null values that no real value of the column already uses."""
    values = pd.concat([f[dim] for f in frames])
    try:
        used = set(values.dropna().unique())
    except TypeError:
        used = set(values.dropna().astype(str).unique())
    label = _MISSING_LABEL
    while label in used:
        label += "'"
    return label


def _decompose(
    d0: pd.DataFrame, d1: pd.DataFrame, dim: str, spec: _Spec, missing: str = _MISSING_LABEL
) -> pd.DataFrame:
    def grouped(d):
        num, den = spec.parts(d)
        key = d[dim].astype(object).where(d[dim].notna(), missing)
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
    baseline: str = ""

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

    def standout(self) -> Optional[pd.Series]:
        """The segment that moved most out of proportion to its size, in the direction of the change, from a
        dimension that did not move evenly. None when the change is broad-based."""
        d = self.delta
        if not d or self.segments.empty or "excess" not in self.segments or self.broad_based:
            return None
        uneven = set(self.dimensions.loc[~(self.dimensions["unevenness"] < _BROAD), "dimension"])
        cand = self.segments[self.segments["dimension"].isin(uneven) & (np.sign(self.segments["contribution"]) == np.sign(d))]
        if cand.empty:
            return None
        return cand.loc[(cand["excess"] * np.sign(d)).idxmax()]

    @property
    def broad_based(self) -> bool:
        """True when every dimension's segments changed roughly in proportion to their size."""
        u = self.dimensions["unevenness"] if "unevenness" in self.dimensions else pd.Series(dtype=float)
        return bool(len(u) and u.notna().all() and (u < _BROAD).all())

    def summary(self) -> str:
        d = self.delta
        if self.baseline:
            lines = [
                f"{self.metric} was {fmt_num(self.after_value)} against an expected {fmt_num(self.before_value)} "
                f"({self.baseline}): {fmt_num(d, signed=True)}, {fmt_pct(self.pct_change, signed=True)}."
            ]
        else:
            lines = [
                f"{self.metric} went from {fmt_num(self.before_value)} to {fmt_num(self.after_value)} "
                f"({fmt_num(d, signed=True)}, {fmt_pct(self.pct_change, signed=True)})."
            ]
        if d == 0 or self.segments.empty:
            return lines[0]
        same = self.segments[np.sign(self.segments["contribution"]) == np.sign(d)]
        vol = "share_of_volume" in self.segments
        if self.broad_based:
            r = same.iloc[0] if not same.empty else self.segments.iloc[0]
            dims = ", ".join(str(x) for x in self.dimensions["dimension"])
            lines.append(
                f"Broad-based: every segment of {dims} moved roughly in proportion to its size, so no single segment "
                f"drove it. The largest, {r['dimension']} = {r['segment']}, gave {fmt_pct(r['share_of_change'])} of the "
                f"change from {fmt_pct(r['share_of_volume'])} of the volume."
            )
            return "\n".join(lines)
        if not same.empty:
            r = same.iloc[0]
            size = f" from {fmt_pct(r['share_of_volume'])} of the volume" if vol and pd.notna(r["share_of_volume"]) else ""
            lines.append(
                f"Largest driver: {r['dimension']} = {r['segment']}, contributing {fmt_num(r['contribution'], signed=True)} "
                f"({fmt_pct(r['share_of_change'])} of the change{size})."
            )
            if vol:
                ex = same.reindex((same["excess"] * np.sign(d)).sort_values(ascending=False).index)
                o = ex.iloc[0]
                if (o["dimension"], o["segment"]) != (r["dimension"], r["segment"]) and abs(o["excess"]) >= 0.1 * abs(d):
                    lines.append(
                        f"  Most out of proportion: {o['dimension']} = {o['segment']} gave {fmt_pct(o['share_of_change'])} "
                        f"of the change from {fmt_pct(o['share_of_volume'])} of the volume."
                    )
            if r["share_of_change"] > 1.01:
                lines.append(
                    f"  That is more than the whole change: other segments moved the opposite way by "
                    f"{fmt_num(d - r['contribution'], signed=True)} in total."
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
        if best is not None and not ("unevenness" in best and pd.notna(best["unevenness"]) and best["unevenness"] < _BROAD):
            lines.append(
                f"Most concentrated dimension: {best['dimension']} (top segment explains {fmt_pct(best['top_share'])})."
            )
        return "\n".join(lines)

    __str__ = summary


# A dimension is "broad-based" when less than this share of the change would have to move between its
# segments for every segment to have changed in proportion to its size.
_BROAD = 0.10


def _volume_share(t: pd.DataFrame) -> pd.Series:
    """Each segment's share of the metric's volume, averaged over the two periods."""
    if "weight_before" in t:
        return ((t["weight_before"].fillna(0) + t["weight_after"].fillna(0)) / 2).astype(float)
    out = pd.Series(0.0, index=t.index)
    n = 0
    for c in ("before", "after"):
        tot = float(t[c].fillna(0).sum())
        if tot > 0:
            out = out + t[c].fillna(0).clip(lower=0) / tot
            n += 1
    return out / n if n else pd.Series(np.nan, index=t.index)


def _with_proportional(t: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Add what each segment would contribute if every segment changed in proportion to its size, and
    the excess beyond that. A big segment contributing a big share is expected; the excess is the news."""
    t = t.copy()
    t["share_of_volume"] = _volume_share(t)
    t["excess"] = t["contribution"] - delta * t["share_of_volume"]
    return t


def _unevenness(t: pd.DataFrame, delta: float) -> float:
    """Share of the change that is not explained by proportional growth (0 = perfectly proportional)."""
    if not delta or t["share_of_volume"].isna().all():
        return float("nan")
    return float(t["excess"].abs().sum() / (2 * abs(delta)))


def _rank_segments(tables: dict, delta: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, dims = [], []
    for dim, t in tables.items():
        t = _with_proportional(t, delta).reset_index()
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
                "unevenness": _unevenness(t, delta),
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


def _subset(d: pd.DataFrame, dim: str, seg, missing: str = _MISSING_LABEL) -> pd.DataFrame:
    if seg == missing:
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
    by = as_list(by)
    missing = [c for c in [period_col, *by] if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found: {missing}")
    spec = _Spec(metric, agg)
    d0, d1 = _select(df, period_col, before), _select(df, period_col, after)
    if d0.empty or d1.empty:
        raise ValueError("no rows for the 'before' or 'after' period")
    v0, v1 = spec.total(d0), spec.total(d1)
    segments, dimensions, path = _explain(d0, d1, by, spec, v1 - v0, max_depth, min_share)
    return ChangeExplanation(name or spec.name, spec.mode, v0, v1, segments, dimensions, path)


def _contributions(d0, d1, dim, spec, ref=None, ref_scale=1.0, missing: str = _MISSING_LABEL) -> pd.DataFrame:
    """Segment contributions to the change d0 -> d1. With ``ref=(r0, r1)``, what each segment usually
    contributes to the change r0 -> r1 is subtracted, leaving only the unusual part."""
    t = _decompose(d0, d1, dim, spec, missing)
    if ref is None:
        return t
    r = _decompose(ref[0], ref[1], dim, spec, missing)["contribution"] * ref_scale
    idx = t.index.union(r.index)
    t = t.reindex(idx)
    t["usual"] = r.reindex(idx).fillna(0.0)
    t["contribution"] = t["contribution"].fillna(0.0) - t["usual"]
    t.index.name = "segment"
    return t


def _explain(d0, d1, by, spec, delta, max_depth, min_share, ref=None, ref_scale=1.0):
    frames = [d0, d1] if ref is None else [d0, d1, ref[0], ref[1]]
    missing = {dim: _missing_label(*frames, dim=dim) for dim in by}
    tables = {dim: _contributions(d0, d1, dim, spec, ref, ref_scale, missing[dim]) for dim in by}
    segments, dimensions = _rank_segments(tables, delta)
    path = []
    cur0, cur1, cref, remaining, parent_change = d0, d1, ref, list(by), delta
    for _ in range(max_depth):
        if not remaining or parent_change == 0:
            break
        best = None
        for dim in remaining:
            t = _contributions(cur0, cur1, dim, spec, cref, ref_scale, missing[dim]) if path else tables[dim]
            t = _with_proportional(t, parent_change)
            u = _unevenness(t, parent_change)
            if np.isfinite(u) and u < _BROAD:
                continue  # every segment of this dimension moved in proportion to its size: nothing to single out
            signed = t["contribution"] * np.sign(parent_change)
            seg = signed.idxmax()
            if best is None or signed[seg] > best[2]:
                best = (dim, seg, float(signed[seg]), float(t.loc[seg, "contribution"]))
        if best is None:
            break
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
        cur0, cur1 = _subset(cur0, dim, seg, missing[dim]), _subset(cur1, dim, seg, missing[dim])
        if cref is not None:
            cref = (
                _subset(cref[0], dim, seg, missing[dim]),
                _subset(cref[1], dim, seg, missing[dim]),
            )
        remaining.remove(dim)
        parent_change = contrib
        if spec.mode == "ratio":
            break  # contributions of a ratio are not additive inside a sub-segment's own ratio; stop at one level
    return segments, dimensions, path


# --------------------------------------------------------------------------------------------------
# Changes over a whole time series
# --------------------------------------------------------------------------------------------------

_SEASON = {"D": 7, "W": 52, "M": 12, "Q": 4}


def _infer_freq(t: pd.Series) -> str:
    u = pd.Series(t.dropna().unique()).sort_values()
    if len(u) < 2:
        return "D"
    gap = u.diff().dropna().median() / pd.Timedelta(days=1)
    for limit, f in ((1.5, "D"), (10, "W"), (45, "M"), (120, "Q")):
        if gap <= limit:
            return f
    return "Y"


@dataclass
class SeriesExplanation:
    """Result of :func:`explain_series`."""

    metric: str
    mode: str
    freq: Optional[str]
    season: Optional[int]
    values: pd.DataFrame
    events: pd.DataFrame
    details: dict
    overall: Optional[ChangeExplanation]
    threshold: float
    overall_by_season: bool = False
    incomplete_reasons: dict = field(default_factory=dict)

    def event(self, period) -> ChangeExplanation:
        """The full segment breakdown of one flagged change (a period from ``events``)."""
        for k, v in self.details.items():
            if str(k) == str(period):
                return v
        raise KeyError(f"no flagged change at {period!r}; flagged: {[str(k) for k in self.details]}")

    def to_frame(self) -> pd.DataFrame:
        return self.values.copy()

    def plot(self, ax=None):
        """Line chart of the metric with the expected values and flagged changes marked (needs matplotlib)."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(9, 3.5))
        x = [str(p) for p in self.values["period"]]
        ax.plot(x, self.values["value"], marker="o", label=self.metric)
        ax.plot(x, self.values["expected"], linestyle="--", alpha=0.6, label="expected")
        for _, e in self.events.iterrows():
            i = x.index(str(e["period"]))
            ax.annotate(e["kind"], (i, e["value"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
            ax.scatter([i], [e["value"]], s=80, facecolors="none", edgecolors="red", zorder=3)
        ax.set_ylabel(self.metric)
        ax.legend(frameon=False)
        if len(x) > 12:
            ax.set_xticks(range(0, len(x), max(1, len(x) // 12)))
        return ax

    def summary(self) -> str:
        v = self.values[~self.values["incomplete"]].dropna(subset=["value"])
        lines = []
        if self.overall is not None:
            o = self.overall
            lines.append(
                f"{self.metric} over {len(v)} periods ({v['period'].iloc[0]} to {v['period'].iloc[-1]}): "
                f"{fmt_num(o.before_value)} -> {fmt_num(o.after_value)} "
                f"({fmt_num(o.delta, signed=True)}, {fmt_pct(o.pct_change, signed=True)}"
                + (f", comparing the first and last {self.season} periods" if self.overall_by_season else "")
                + ")."
            )
            drivers = o.segments[np.sign(o.segments["contribution"]) == np.sign(o.delta)] if o.delta else o.segments.iloc[:0]
            if o.delta and o.broad_based:
                lines.append("  Spread across every segment in proportion to its size; no single segment drove it.")
            elif not drivers.empty:
                r = o.standout()
                r = drivers.iloc[0] if r is None else r
                size = (f", {fmt_pct(r['share_of_change'])} of the change from {fmt_pct(r['share_of_volume'])} of the volume"
                        if "share_of_volume" in r and pd.notna(r["share_of_volume"]) else "")
                lines.append(
                    f"  Main driver overall: {r['dimension']} = {r['segment']} ({fmt_num(r['contribution'], signed=True)}{size})."
                )
        how = (
            f"compared with the same change one season ({self.season} periods) earlier"
            if self.season
            else "compared with the usual period-to-period change"
        )
        if self.events.empty:
            lines.append(f"No unusual changes found ({how}).")
            return "\n".join(lines + self._notes())
        lines.append(f"{len(self.events)} unusual change(s), {how}:")
        for _, e in self.events.iterrows():
            w = int(e.get("window", 1) or 1)
            if w > 1 and pd.notna(e.get("end")):
                line = (
                    f"  {e['period']}  {e['kind']:<10} to {fmt_num(e['value'])} by {e['end']} ({w} periods) "
                    f"vs expected {fmt_num(e['expected'])} ({fmt_num(e['unusual_change'], signed=True)})"
                )
            elif w > 1:
                line = (
                    f"  {e['period']}  {e['kind']:<10} averaging {fmt_num(e['value'])} over the next {w} periods "
                    f"vs {fmt_num(e['expected'])} expected from the {w} before ({fmt_num(e['unusual_change'], signed=True)})"
                )
            else:
                line = (
                    f"  {e['period']}  {e['kind']:<10} {fmt_num(e['value'])} vs expected {fmt_num(e['expected'])} "
                    f"({fmt_num(e['unusual_change'], signed=True)})"
                )
            if e.get("broad_based", False):
                line += "; spread across segments in proportion to their size"
            elif isinstance(e["driver"], str) and e["driver"]:
                line += f"; driven by {e['driver']} ({fmt_num(e['driver_contribution'], signed=True)}"
                line += f", {fmt_pct(e['driver_share'])})" if pd.notna(e["driver_share"]) else ")"
            lines.append(line)
        lines.append("Use .event(period) for the full breakdown of one change.")
        return "\n".join(lines + self._notes())

    def _notes(self) -> list:
        out = []
        if "incomplete" in self.values:
            for _, r in self.values[self.values["incomplete"]].iterrows():
                why = self.incomplete_reasons.get(str(r["period"]), "is only partly covered by the data")
                out.append(
                    f"Note: {r['period']} {why}, so its value "
                    f"({fmt_num(r['value'])}) is not comparable and was not checked for changes."
                )
        return out

    __str__ = summary


def explain_series(
    df: pd.DataFrame,
    metric: Metric,
    by: Sequence[str],
    time_col: str,
    *,
    agg: str = "sum",
    freq: Optional[str] = None,
    season: Union[int, str, None] = "auto",
    threshold: float = 3.5,
    max_events: int = 10,
    window: Union[int, str] = "auto",
    max_depth: int = 2,
    min_share: float = 0.6,
    name: Optional[str] = None,
) -> SeriesExplanation:
    """Find the unusual changes in a metric over time and explain each one by segment.

    Where :func:`explain_change` compares two periods you pick, this walks the whole series. It
    flags periods whose change is unusual, labels each as a one-period **spike**/**dip** (it goes
    back), a lasting **jump**/**drop** (it stays) or a gradual **rise**/**decline**, and breaks each one down across the ``by`` dimensions.

    What counts as unusual:

    * With a seasonal cycle (``season``), each period-to-period change is compared with the same
      change one season earlier ("Q3 always dips; did it dip more than usual?"). The segment
      breakdown then explains only the part beyond the usual seasonal move.
    * Without one, each change is compared with the typical period-to-period change, so a steady
      trend is not flagged but a break in it is.
    * Gradual changes, where the level drifts over several periods without any single step
      standing out, are found by comparing the ``window`` periods before each point with the
      ``window`` after. They are reported as a **rise** or **decline**.

    A first or last period that the data covers only partly is marked ``incomplete`` and never
    reported as a change, nor used as a baseline: either its timestamps cover under 70% of the
    period (an export taken mid-month), or it has under 20% of the rows of the median period (one
    late-night ride on the day before the data really starts).

    A change is flagged when it is more than ``threshold`` robust standard deviations (from the
    median absolute deviation of all changes) away from what was expected.

    Parameters
    ----------
    metric, by, agg, max_depth, name:
        As in :func:`explain_change`.
    min_share:
        Drill into a sub-segment only when it explains at least this share of its parent's change.
        Higher than in :func:`explain_change` so a change spread evenly is not pinned on one part.
    time_col:
        Dates (bucketed into periods of ``freq``) or already-ordered period labels such as
        ``"2024-Q1"``. Labels are sorted as they sort naturally.
    freq:
        ``"D"``, ``"W"``, ``"M"``, ``"Q"`` or ``"Y"`` for date columns. Inferred when omitted.
    season:
        Periods per seasonal cycle. ``"auto"`` uses 7 for daily, 52 for weekly, 12 for monthly
        and 4 for quarterly data when there are at least two full cycles plus one period;
        ``None`` turns seasonality off.
    threshold:
        How unusual a change must be to be flagged (robust z-score). Lower finds more. The default
        3.5 was chosen by simulation: on three years of monthly data with no real change, about 1 run
        in 20 reports anything, while an 8% drop in one segment is found about 94% of the time.
    max_events:
        Report at most this many changes, the largest first.
    window:
        How many periods on each side to compare when looking for gradual changes (a ramp over
        several weeks that no single step reveals). ``"auto"`` uses an eighth of the series,
        between 3 and 13 periods.
    """
    by = as_list(by)
    missing = [c for c in [time_col, *by] if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found: {missing}")
    spec = _Spec(metric, agg)
    t = df[time_col]

    if pd.api.types.is_datetime64_any_dtype(t) or isinstance(t.dtype, pd.PeriodDtype) or freq is not None:
        if isinstance(t.dtype, pd.PeriodDtype):
            freq = (freq or pd.PeriodIndex(t.dropna()).freqstr).upper()[0]
            per = t.dt.asfreq(freq)
            raw_times = None
        else:
            t = pd.to_datetime(t)
            freq = (freq or _infer_freq(t)).upper()[0]
            per = t.dt.to_period(freq)
            raw_times = t
        keyed = df.assign(_period=per)
        periods = list(pd.period_range(per.min(), per.max(), freq=per.dt.freq))
    else:
        freq = None
        raw_times = None
        keyed = df.assign(_period=t)
        periods = sorted(t.dropna().unique())
    keyed = keyed[keyed["_period"].notna()]
    groups = {k: g for k, g in keyed.groupby("_period", sort=False)}
    frames = [groups.get(p, keyed.iloc[:0]) for p in periods]
    n = len(periods)
    if n < 3:
        raise ValueError(f"need at least 3 periods to find unusual changes, got {n}")

    y = np.array([spec.total(f) if len(f) else np.nan for f in frames], dtype=float)
    if season == "auto":
        s = _SEASON.get(freq) if freq else None
        season = s if s and n >= 2 * s + 1 else None
    elif season is not None:
        season = int(season)
        if season < 2 or n < season + 2:
            raise ValueError(f"season={season} needs at least {season + 2} periods, got {n}")

    # A first or last period that the data covers only partly (data starting on a Wednesday,
    # an export taken mid-month, or one stray row from the day before the data really starts)
    # would look like a fall. Mark it, keep it out of every comparison and never report it as a change.
    incomplete = np.zeros(n, dtype=bool)
    reasons = {}
    counts = np.array([len(f) for f in frames], dtype=float)
    med_count = float(np.median(counts[counts > 0])) if (counts > 0).any() else 0.0
    for k in (0, n - 1):
        if 0 < counts[k] < 0.2 * med_count:
            incomplete[k] = True
            reasons[str(periods[k])] = (
                f"has {int(counts[k]):,} row(s) against a median of {med_count:,.0f} per period"
            )
    if raw_times is not None and freq != "D":
        per_count = keyed.assign(_t=raw_times).groupby("_period")["_t"].nunique()
        if per_count.median() > 1:  # timestamps are finer than the periods, so coverage can be judged
            for k in (0, n - 1):
                g = groups.get(periods[k])
                if g is None or not len(g) or incomplete[k]:
                    continue
                p = periods[k]
                start_t, end_t = p.start_time, p.end_time
                ts = raw_times.loc[g.index]
                length = (end_t - start_t) / pd.Timedelta(days=1)
                covered = ((end_t - ts.min()) if k == 0 else (ts.max() - start_t)) / pd.Timedelta(days=1)
                if covered < 0.7 * length:
                    incomplete[k] = True
    y_obs = y
    y = y_obs.copy()
    y[incomplete] = np.nan  # an incomplete period is not a baseline for anything

    step = np.full(n, np.nan)
    step[1:] = y[1:] - y[:-1]
    level = float(np.nanmedian(np.abs(y))) if np.isfinite(y).any() else 0.0

    def robust_scale(r, floor):
        f = r[np.isfinite(r)]
        mad = 1.4826 * float(np.median(np.abs(f - np.median(f)))) if f.size else 0.0
        return max(mad, floor, 1e-12)

    # Business series usually grow by a percentage, so seasonal swings grow with them. For positive
    # series, last season's change is scaled by how much bigger the series is now (``growth``) and
    # changes are judged relative to the level they start from.
    positive = bool(np.isfinite(y).any() and np.nanmin(y) > 0)
    growth = np.ones(n)
    norm = np.ones(n)
    # A near-zero baseline (a period far below the usual level) cannot anchor a comparison: it would
    # turn into a growth factor of thousands. Steps that start from one are not used as references.
    weak = np.zeros(n, dtype=bool)
    if season and positive:
        with np.errstate(invalid="ignore"):
            weak = np.isfinite(y) & (y < 0.1 * level)
        base = y[:n - season - 1]
        ratio = np.where(weak[:n - season - 1] | ~np.isfinite(base), 1.0, y[season:n - 1] / np.where(base > 0, base, 1.0))
        growth[season + 1:] = np.clip(np.nan_to_num(ratio, nan=1.0), 0.25, 4.0)
        norm[1:] = np.fmax(y[:-1], 0.1 * level)
    floor = 0.005 if (season and positive) else 0.005 * level
    if season:
        # Pass 1 measures how noisy the seasonal comparison is. Pass 2 walks forward in time and,
        # once a change is flagged, uses its expected value as the reference for later seasons, so a
        # spike last July does not make this July look unusual.
        first = np.full(n, np.nan)
        ref_step = np.where(weak[:n - season - 1], np.nan, step[1:n - season])
        first[season + 1:] = (step[season + 1:] - growth[season + 1:] * ref_step) / norm[season + 1:]
        scale = robust_scale(first, floor)
        clean = step.copy()
        reused = np.zeros(n, dtype=bool)  # the reference change a season earlier was itself unusual
        expected_step = np.full(n, np.nan)
        for i in range(season + 1, n):
            ref = np.nan if weak[i - season - 1] else clean[i - season]
            reused[i] = clean[i - season] != step[i - season] and np.isfinite(step[i - season])
            expected_step[i] = growth[i] * ref
            if np.isfinite(step[i]) and np.isfinite(ref) and abs(step[i] - expected_step[i]) / norm[i] > threshold * scale:
                clean[i] = expected_step[i]
    else:
        reused = np.zeros(n, dtype=bool)
        typical = np.nanmedian(step[1:]) if np.isfinite(step[1:]).any() else 0.0
        expected_step = np.full(n, np.nan)
        expected_step[1:] = typical
        scale = robust_scale(step - expected_step, floor)
    resid = step - expected_step
    expected = np.full(n, np.nan)
    expected[1:] = y[:-1] + expected_step[1:]
    z = resid / norm / scale

    for k in np.flatnonzero(incomplete):
        z[k] = np.nan
        if k + 1 < n:
            z[k + 1] = np.nan  # the change out of a partial first period is not real either
    flagged = np.isfinite(z) & (np.abs(z) > threshold)

    rows, details, used = [], {}, set()

    def record(i, kind, lasting, value, expect, zval, d0, d1, ref, base, window=1, ref_scale=1.0, detail_expect=None):
        delta = value - expect
        dexp = expect if detail_expect is None else detail_expect
        ddelta = value - dexp
        delta_total = ddelta * window if (spec.mode == "additive" and window > 1) else ddelta
        segs, dims, path = _explain(d0, d1, by, spec, delta_total, max_depth, min_share, ref, ref_scale)
        if spec.mode == "additive" and window > 1:
            # windows are summed; report them per period so they compare with the values
            for t_ in (segs,):
                for c in ("before", "after", "contribution", "change", "usual"):
                    if c in t_:
                        t_[c] = t_[c] / window
            if not dims.empty:
                dims["top_contribution"] = dims["top_contribution"] / window
            for p_ in path:
                p_["contribution"] /= window
        exp = ChangeExplanation(name or spec.name, spec.mode, float(dexp), float(value), segs, dims, path, base)
        details[periods[i]] = exp
        drv = segs[np.sign(segs["contribution"]) == np.sign(ddelta)] if not segs.empty else segs
        top = exp.standout()
        if top is None and not exp.broad_based:
            top = drv.iloc[0] if not drv.empty else None
        broad = exp.broad_based
        driver = "" if broad else " / ".join(f"{q['dimension']}={q['segment']}" for q in path) if path else (
            f"{top['dimension']}={top['segment']}" if top is not None else ""
        )
        dcontrib = path[-1]["contribution"] if path else (float(top["contribution"]) if top is not None else np.nan)
        rows.append(
            {
                "period": periods[i],
                "kind": kind,
                "value": float(value),
                "expected": float(expect),
                "unusual_change": float(delta),
                "z": float(zval),
                "lasting": lasting,
                "driver": driver,
                "driver_contribution": float(dcontrib),
                "driver_share": float(dcontrib / ddelta) if ddelta else np.nan,
                "broad_based": broad,
            }
        )

    def returns(a, b):
        # period b's change undoes period a's: opposite direction, similar size
        return (
            0 < b < n
            and np.isfinite(resid[b])
            and np.isfinite(resid[a])
            and np.sign(resid[b]) == -np.sign(resid[a])
            and 0.5 <= abs(resid[b]) / max(abs(resid[a]), 1e-300) <= 2.0
        )

    # 1. sudden changes: one period's move is far from what was expected
    for i in np.argsort(-np.nan_to_num(np.abs(z), nan=-1.0)):
        if not flagged[i] or i in used or len(rows) >= max_events:
            continue
        nxt = i + 1
        is_spike = returns(i, nxt) and not incomplete[min(nxt, n - 1)]
        prv = i - 1
        if not is_spike and prv >= 1 and prv not in used and np.isfinite(z[prv]) and abs(z[prv]) > threshold / 2 and returns(prv, i):
            # the flagged move is the return from a smaller spike in the period before
            i, nxt, is_spike = prv, i, True
        if not is_spike:
            # a run of moves in the same direction (a climb over several weeks) is one change
            a = b = i
            same = lambda k: (  # noqa: E731
                1 <= k < n and k not in used and not incomplete[k] and np.isfinite(z[k])
                and np.sign(z[k]) == np.sign(z[i]) and abs(z[k]) > threshold / 2
            )
            while same(a - 1):
                a -= 1
            while same(b + 1):
                b += 1
            if b > a:
                ref = (frames[a - 1 - season], frames[b - season]) if season and a - 1 - season >= 0 else None
                if not len(frames[a - 1]) or not len(frames[b]):
                    continue
                used.update(range(a, b + 1))
                exp_end = y[a - 1] + np.nansum(expected_step[a:b + 1])
                g = growth[a] if season else 1.0
                ok_ref = ref is not None and len(ref[0]) and len(ref[1]) and not reused[a:b + 1].any()
                if season and ok_ref:
                    dexp = y[a - 1] + g * (y[b - season] - y[a - 1 - season])
                    base = f"{periods[a - 1]} plus the {periods[a - 1 - season]} -> {periods[b - season]} change"
                elif season:
                    ref, dexp = None, y[a - 1]
                    base = f"{periods[a - 1]}; last season's matching change is not usable"
                else:
                    dexp = y[a - 1]
                    base = f"the level before it started, {periods[a - 1]}"
                kind = "rise" if z[i] > 0 else "decline"
                record(a, kind, True, y[b], exp_end, z[i], frames[a - 1], frames[b], ref, base,
                       ref_scale=g, detail_expect=dexp)
                rows[-1]["window"] = b - a + 1
                rows[-1]["end"] = periods[b]
                continue
        ref = (frames[i - 1 - season], frames[i - season]) if season else None
        if not len(frames[i - 1]) or not len(frames[i]) or (ref and (not len(ref[0]) or not len(ref[1]))):
            continue
        used.update({i, nxt} if is_spike else {i})
        up = resid[i] > 0
        kind = ("spike" if up else "dip") if is_spike else ("jump" if up else "drop")
        if season and reused[i]:
            # last season's matching change was itself unusual, so explain the plain change from the
            # previous period rather than subtract an abnormal reference
            base = f"{periods[i - 1]}; the same change a season earlier was itself unusual, so it is not used"
            record(i, kind, not is_spike, y[i], expected[i], z[i], frames[i - 1], frames[i], None, base,
                   detail_expect=y[i - 1])
        else:
            base = (
                f"{periods[i - 1]} plus the {periods[i - 1 - season]} -> {periods[i - season]} change"
                + (", scaled for growth" if positive and abs(growth[i] - 1) > 1e-9 else "")
                if season
                else f"the previous period, {periods[i - 1]}"
            )
            record(i, kind, not is_spike, y[i], expected[i], z[i], frames[i - 1], frames[i], ref, base,
                   ref_scale=growth[i], detail_expect=None if season else y[i - 1])

    # 2. gradual changes: the level over the next `window` periods differs from the `window` before,
    #    even though no single step stood out (a ramp over several weeks).
    w = window if window != "auto" else max(3, min(13, n // 8))
    w = int(w)
    if w >= 2 and n >= 2 * w + (season or 0):
        base_series = y.astype(float).copy()
        for k in np.flatnonzero(incomplete):
            base_series[k] = np.nan
        if season:
            b = np.full(n, np.nan)
            if np.nanmin(base_series) > 0:
                # growth on the same period a season ago; ratios, because seasonal swings scale with size
                lb = np.log(base_series)
                b[season:] = lb[season:] - lb[:-season]
            else:
                b[season:] = base_series[season:] - base_series[:-season]
        else:
            b = base_series
        drift = 0.0 if season else (np.nanmedian(np.diff(b)) if np.isfinite(np.diff(b)).any() else 0.0)
        sigma = robust_scale(np.diff(b), 0.005 if season and np.nanmin(base_series) > 0 else 0.005 * level) / np.sqrt(2)
        sd = sigma * np.sqrt(np.pi / w)
        shift = np.full(n, np.nan)
        lo = (season or 0) + w
        for i in range(lo, n - w + 1):
            before_w, after_w = b[i - w:i], b[i:i + w]
            if np.isfinite(before_w).sum() >= w - 1 and np.isfinite(after_w).sum() >= w - 1:
                shift[i] = np.nanmedian(after_w) - np.nanmedian(before_w) - drift * w
        zs = shift / sd
        step_events = [k for k in used]
        cand = [i for i in range(n) if np.isfinite(zs[i]) and abs(zs[i]) > threshold]
        for i in sorted(cand, key=lambda k: -abs(zs[k])):
            if len(rows) >= max_events:
                break
            if any(abs(i - k) <= w // 2 + 1 for k in step_events) or any(abs(i - k) < w for k in used):
                continue  # already explained by a sudden change, or part of a gradual one already reported
            if abs(zs[i]) < np.nanmax(np.abs(zs[max(0, i - w):i + w])):
                continue  # keep the clearest point of each shift
            a_idx, b_idx = list(range(i - w, i)), list(range(i, i + w))
            d0 = keyed[keyed["_period"].isin([periods[k] for k in a_idx])]
            d1 = keyed[keyed["_period"].isin([periods[k] for k in b_idx])]
            ref = None
            if season:
                ref = (
                    keyed[keyed["_period"].isin([periods[k - season] for k in a_idx])],
                    keyed[keyed["_period"].isin([periods[k - season] for k in b_idx])],
                )
            if not len(d0) or not len(d1):
                continue
            v_after, v_before = spec.total(d1), spec.total(d0)
            g = 1.0
            if season:
                r0, r1 = spec.total(ref[0]), spec.total(ref[1])
                g = v_before / r0 if positive and r0 else 1.0
            if spec.mode == "additive":
                v_after, v_before = v_after / w, v_before / w
            expect = v_before + (
                (g * (r1 - r0) / (w if spec.mode == "additive" else 1)) if season else drift * w
            )
            kind = "rise" if shift[i] > 0 else "decline"
            base = (
                f"the {w} periods before, plus the same change a season earlier"
                if season
                else f"the {w} periods before ({periods[i - w]} to {periods[i - 1]})"
            )
            used.update(range(i - w // 2, i + w // 2 + 1))
            record(i, kind, True, v_after, expect, zs[i], d0, d1, ref, base,
                   window=w if spec.mode == "additive" else 1, ref_scale=g,
                   detail_expect=None if season else v_before)
            rows[-1]["window"] = w

    events = pd.DataFrame(
        rows,
        columns=["period", "kind", "value", "expected", "unusual_change", "z", "lasting", "driver",
                 "driver_contribution", "driver_share", "broad_based", "window", "end"],
    )
    events["window"] = events["window"].fillna(1).astype(int) if len(events) else events["window"]
    if not events.empty:
        events = events.sort_values("period", key=lambda c: c.map(periods.index)).reset_index(drop=True)

    values = pd.DataFrame(
        {"period": periods, "value": y_obs, "expected": expected, "change": step, "expected_change": expected_step,
         "unusual_change": resid, "z": z, "flagged": False, "incomplete": incomplete}
    )
    values.loc[values["period"].isin(list(details)), "flagged"] = True

    overall = None
    present = [k for k, f in enumerate(frames) if len(f) and not incomplete[k]]
    if len(present) >= 2:
        if season and present[-1] - present[0] + 1 >= 2 * season:
            a = periods[present[0]:present[0] + season]
            b = periods[present[-1] - season + 1:present[-1] + 1]
            by_season = True
        else:
            a, b, by_season = [periods[present[0]]], [periods[present[-1]]], False
        d0, d1 = keyed[keyed["_period"].isin(a)], keyed[keyed["_period"].isin(b)]
        v0, v1 = spec.total(d0), spec.total(d1)
        segs, dims, path = _explain(d0, d1, by, spec, v1 - v0, max_depth, min_share)
        overall = ChangeExplanation(name or spec.name, spec.mode, v0, v1, segs, dims, path)
    else:
        by_season = False
    return SeriesExplanation(
        name or spec.name, spec.mode, freq, season, values, events, details, overall, threshold, by_season,
        reasons,
    )
