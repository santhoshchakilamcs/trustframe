"""Find data problems you did not think to write a rule for.

``scan(df, target=..., time_col=...)`` looks for the problems that rule-based
validators miss: target leakage, placeholder values posing as data (-999,
"N/A", 1970-01-01), unit changes over time, numbers stored as text,
duplicates hiding behind case/whitespace or an ID column, and more.

    >>> report = tf.scan(df, target="churned", time_col="signup_date")
    >>> print(report)
    >>> report.to_frame()
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ._util import as_list, auc_score, spearman

__all__ = ["scan", "QualityReport", "Issue", "CHECKS"]

SENTINEL_NUMBERS = (-1, -9, -99, -999, -9999, -99999, 99, 999, 9999, 99999, 999999, 9999999)
SENTINEL_STRINGS = {
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "?", "unknown", "missing",
    "undefined", "#n/a", "tbd", "not available", "no data", "empty",
}
SENTINEL_DATES = ("1900-01-01", "1899-12-30", "1970-01-01", "2099-12-31", "9999-12-31")
_POST_OUTCOME_TOKENS = re.compile(
    r"(refund|cancel|churn|close|closed|termin|outcome|result|label|target|after|post_|_post|final|"
    r"resolv|chargeback|default|return|end_date|exit|lost|won|converted)",
    re.I,
)
_CODE_NAME = re.compile(r"(code|sku|invoice|order|_no$|^no$|number|num$|ref|_id$|^id$)", re.I)
_ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|guid|_key$|^key$)", re.I)
_SEV = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Issue:
    severity: str  # "high" | "medium" | "low"
    kind: str
    column: Optional[str]
    message: str
    details: dict = field(default_factory=dict)

    def __str__(self) -> str:
        col = f"[{self.column}] " if self.column is not None else ""
        return f"{self.severity.upper():<6} {self.kind:<14} {col}{self.message}"


class QualityReport:
    """Issues found by :func:`scan`, most severe first."""

    def __init__(self, issues: list[Issue], n_rows: int, n_cols: int):
        self.issues = sorted(issues, key=lambda i: (_SEV.get(i.severity, 9), i.kind, str(i.column)))
        self.n_rows = n_rows
        self.n_cols = n_cols

    def __iter__(self):
        return iter(self.issues)

    def __len__(self) -> int:
        return len(self.issues)

    def __getitem__(self, i):
        return self.issues[i]

    @property
    def high(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "high"]

    def by_kind(self, kind: str) -> list[Issue]:
        return [i for i in self.issues if i.kind == kind]

    def columns(self, kind: Optional[str] = None) -> list:
        return sorted({i.column for i in self.issues if i.column is not None and (kind is None or i.kind == kind)}, key=str)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"severity": i.severity, "kind": i.kind, "column": i.column, "message": i.message} for i in self.issues],
            columns=["severity", "kind", "column", "message"],
        )

    def summary(self) -> str:
        head = f"QualityReport: {self.n_rows:,} rows x {self.n_cols} columns, {len(self.issues)} issue(s)"
        if not self.issues:
            return head + " - nothing suspicious found."
        counts = pd.Series([i.severity for i in self.issues]).value_counts()
        head += " (" + ", ".join(f"{counts.get(s, 0)} {s}" for s in _SEV if counts.get(s, 0)) + ")"
        return "\n".join([head] + [f"  {i}" for i in self.issues])

    __str__ = summary

    def __repr__(self) -> str:
        return f"<QualityReport issues={len(self.issues)} high={len(self.high)}>"


# --------------------------------------------------------------------------- helpers


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _is_texty(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)


def _nunique(s: pd.Series) -> Optional[int]:
    """Number of distinct values, or None when the column holds unhashable values (lists, dicts, arrays)."""
    try:
        return int(s.nunique())
    except TypeError:
        return None


def _id_like(df: pd.DataFrame) -> list:
    out = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        if _ID_NAME.search(str(c)):
            out.append(c)
            continue
        if n >= 20 and (pd.api.types.is_integer_dtype(s) or s.dtype == object or pd.api.types.is_string_dtype(s)):
            nn = s.dropna()
            k = _nunique(nn)
            if k is None:
                continue  # nested values are not identifiers
            if len(nn) == n and k == n:
                if not pd.api.types.is_integer_dtype(s) and nn.astype(str).str.len().median() > 60:
                    continue  # free text, not an identifier
                out.append(c)
    return out


# --------------------------------------------------------------------------- checks


def _check_missing(df, ctx):
    out = []
    for c in df.columns:
        share = float(df[c].isna().mean()) if len(df) else 0.0
        if 0.5 < share < 1:
            sev = "high" if share > 0.95 else "medium"
            out.append(Issue(sev, "missing", c, f"{share:.0%} of values are missing", {"share": share}))
        elif 0.2 <= share <= 0.5:
            out.append(
                Issue(
                    "low",
                    "missing",
                    c,
                    f"{share:.0%} of values are missing; a dropna() or a join on this column loses that share of rows",
                    {"share": share},
                )
            )
    return out


def _check_constant(df, ctx):
    out = []
    for c in df.columns:
        try:
            k = df[c].nunique(dropna=False)
        except TypeError:
            continue
        if k <= 1 and len(df):
            val = df[c].iloc[0]
            val = val.item() if hasattr(val, "item") else val
            out.append(Issue("low", "constant", c, f"every row has the same value ({val!r}); carries no information", {"value": val}))
    return out


def _check_sentinels(df, ctx):
    out = []
    for c in df.columns:
        s = df[c].dropna()
        if len(s) < 20:
            continue
        if _is_numeric(s):
            vc = s.value_counts()
            for v in SENTINEL_NUMBERS:
                if v not in vc.index:
                    continue
                cnt = int(vc[v])
                if cnt < max(3, 0.005 * len(s)):
                    continue
                others = s[s != v]
                if len(others) < 10:
                    continue
                lo, hi = float(others.min()), float(others.max())
                # A placeholder sits clearly apart from the real values: a negative code in a column that is
                # otherwise never negative, or a gap of more than a tenth of the real range. 99 next to a
                # maximum of 98 is just the top of the data.
                gap = lo - v if v < lo else v - hi
                apart = (v < 0 <= lo) or gap > 0.1 * (hi - lo)
                if (v < lo or v > hi) and apart:
                    out.append(
                        Issue(
                            "medium",
                            "placeholder",
                            c,
                            f"value {v} appears {cnt:,} times ({cnt / len(s):.1%}) outside the range of every other "
                            f"value [{lo:g}, {hi:g}]; probably a placeholder for missing",
                            {"value": v, "count": cnt},
                        )
                    )
        elif pd.api.types.is_datetime64_any_dtype(s):
            ts = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            norm = ts.dt.normalize()
            for d in SENTINEL_DATES:
                cnt = int((norm == pd.Timestamp(d)).sum())
                if cnt >= max(2, 0.001 * len(s)):
                    out.append(
                        Issue("medium", "placeholder", c, f"date {d} appears {cnt:,} times; usually a default, not a real date", {"value": d, "count": cnt})
                    )
        elif _is_texty(s):
            st = s.astype(str)
            norm = st.str.strip().str.lower()
            mask = norm.isin(SENTINEL_STRINGS)
            cnt = int(mask.sum())
            if cnt:
                examples = list(pd.unique(st[mask]))[:5]
                sev = "medium" if cnt / len(s) >= 0.01 else "low"
                out.append(
                    Issue(
                        sev,
                        "placeholder",
                        c,
                        f"{cnt:,} values look like missing-value placeholders {examples} but are not null",
                        {"count": cnt, "examples": examples},
                    )
                )
    return out


def _check_types(df, ctx):
    out = []
    for c in df.columns:
        s = df[c]
        if s.dtype != object and not pd.api.types.is_string_dtype(s):
            continue
        nn = s.dropna()
        if len(nn) < 10:
            continue
        txt = nn.astype(str)
        num = pd.to_numeric(txt.str.replace(",", "", regex=False).str.strip(), errors="coerce")
        share = float(num.notna().mean())
        placeholder = txt.str.strip().str.lower().isin(SENTINEL_STRINGS)
        if share == 1:
            out.append(Issue("low", "type", c, "numbers stored as text; convert with pd.to_numeric"))
        elif share >= 0.8:
            nonnum = txt[num.isna() & ~placeholder].str.strip()
            bad = list(pd.unique(nonnum))[:5]
            prefixed = nonnum.str.extract(r"^([A-Za-z]{1,3})(\d+)$")
            if len(nonnum) and prefixed[0].notna().mean() >= 0.8:
                top = prefixed[0].value_counts()
                pre, cnt = str(top.index[0]), int(top.iloc[0])
                out.append(
                    Issue(
                        "medium",
                        "code_prefix",
                        c,
                        f"{cnt:,} values are an ordinary code with the prefix {pre!r} (e.g. {nonnum[prefixed[0] == pre].iloc[0]!r}); "
                        "a prefix like this usually marks a different kind of record (cancellation, credit note, return, test). "
                        "Decide whether to filter or treat them separately",
                        {"prefix": pre, "count": cnt},
                    )
                )
                continue
            if _CODE_NAME.search(str(c)) or nonnum.str.contains(r"\d").mean() >= 0.8:
                out.append(
                    Issue(
                        "low",
                        "type",
                        c,
                        f"identifier/code column with mixed formats (e.g. {bad[:3]}); keep it as text, do not convert to numbers",
                    )
                )
                continue
            if not bad:
                out.append(
                    Issue(
                        "medium",
                        "type",
                        c,
                        f"numbers stored as text because {int((num.isna()).sum()):,} placeholder value(s) "
                        f"{list(pd.unique(txt[num.isna()]))[:3]} block conversion; use pd.to_numeric(errors='coerce')",
                        {"numeric_share": share, "covers_placeholders": True},
                    )
                )
            else:
                out.append(
                    Issue(
                        "medium",
                        "type",
                        c,
                        f"{share:.0%} of values are numeric but the column is text; non-numeric values include {bad}",
                        {"numeric_share": share, "examples": bad},
                    )
                )
    return out


def _check_duplicates(df, ctx):
    out = []
    n = len(df)
    if n == 0:
        return out
    try:
        exact = int(df.duplicated().sum())
    except TypeError:
        return out
    if exact:
        sev = "medium" if exact / n > 0.01 else "low"
        out.append(Issue(sev, "duplicates", None, f"{exact:,} rows are exact duplicates of another row", {"count": exact}))
    ids = [c for c in ctx["id_cols"] if c in df.columns]
    if ids and len(ids) < df.shape[1]:
        rest = df.drop(columns=ids)
        dup_wo_id = int(rest.duplicated().sum())
        if dup_wo_id > exact:
            k = dup_wo_id - exact
            common = _shared_common_value(rest, rest.duplicated(keep=False) & ~df.duplicated(keep=False))
            if common:
                col, val = common
                msg = (
                    f"{k:,} rows are identical apart from their ID column(s) {ids}, but they all have {col} = {val!r}, "
                    f"the column's most common value; identical simple records like these are likely real, separate "
                    "people or items (for example new customers on the same plan), so check before removing them"
                )
                sev = "low"
            else:
                msg = f"{k:,} rows are identical apart from their ID column(s) {ids}; possible double entry"
                sev = "medium"
            out.append(Issue(sev, "duplicates", None, msg, {"count": k, "id_columns": ids}))
    text_cols = [c for c in df.columns if _is_texty(df[c])]
    if text_cols:
        norm = df.copy()
        for c in text_cols:
            norm[c] = (
                df[c].astype(str).str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()
            )
        base = norm.drop(columns=ids) if ids and len(ids) < df.shape[1] else norm
        ref = df.drop(columns=ids) if ids and len(ids) < df.shape[1] else df
        near = int(base.duplicated().sum()) - int(ref.duplicated().sum())
        if near > 0:
            out.append(
                Issue(
                    "medium",
                    "duplicates",
                    None,
                    f"{near:,} more rows become duplicates after normalizing case, whitespace and punctuation in text columns",
                    {"count": near},
                )
            )
    return out


def _shared_common_value(rest: pd.DataFrame, mask: pd.Series):
    """(column, value) when every masked row has the same value in a numeric column and that value is the
    column's most common or smallest one (tenure 1 for new customers), else None."""
    d = rest[mask]
    if d.empty:
        return None
    for c in rest.columns:
        if not _is_numeric(rest[c]) or pd.api.types.is_bool_dtype(rest[c]) or rest[c].nunique() < 5:
            continue
        vals = d[c].dropna().unique()
        if len(vals) != 1:
            continue
        v = vals[0]
        col = rest[c].dropna()
        if v == col.mode().iloc[0] or v == col.min():
            return c, v.item() if hasattr(v, "item") else v
    return None


def _share(k: int, n: int) -> str:
    return f"{k / n:.1%}" if k / n >= 0.001 or k == 0 else f"{k / n:.2%}"


def _merge_repeats(issues: list) -> list:
    """One line for issues that say the same thing several times."""
    out = list(issues)
    # zero values in the same rows of several columns
    groups = {}
    for i in out:
        if i.kind == "sign" and "rows_key" in i.details:
            groups.setdefault((i.details["rows_key"], i.details["zero"]), []).append(i)
    for (_, zero), same in groups.items():
        if len(same) < 2:
            continue
        cols = [i.column for i in same]
        merged = Issue(
            same[0].severity,
            "sign",
            None,
            f"{len(cols)} columns {cols} are zero on the same {zero:,} rows in otherwise positive columns; "
            "one cause (free items, test rows or missing measurements) explains all of them",
            {"zero": zero, "columns": cols},
        )
        out = [i for i in out if i not in same] + [merged]
    # a type issue that already explains placeholders in the same column
    covered = {i.column for i in out if i.kind == "type" and i.details.get("covers_placeholders")}
    out = [i for i in out if not (i.kind == "placeholder" and i.column in covered)]
    # constant columns
    const = [i for i in out if i.kind == "constant"]
    if len(const) >= 2:
        listing = ", ".join(f"{i.column} ({i.details.get('value')!r})" for i in const)
        out = [i for i in out if i.kind != "constant"] + [
            Issue(
                "low",
                "constant",
                None,
                f"{len(const)} columns have the same value in every row and carry no information: {listing}",
                {"columns": [i.column for i in const]},
            )
        ]
    return out


def _check_unit_shift(df, ctx):
    out = []
    time_col = ctx["time_col"]
    if time_col is None or time_col not in df.columns:
        return out
    order = df[time_col].sort_values(kind="mergesort").index
    level_pairs = set()
    skip = {time_col, ctx["target"], *ctx["id_cols"]}
    for c in df.columns:
        if c in skip or not _is_numeric(df[c]):
            continue
        s = df.loc[order, [c, time_col]].dropna()
        n = len(s)
        if n < 60:
            continue
        v = s[c].to_numpy(dtype=float)
        if s[c].nunique() <= 12 and np.all(v == np.round(v)):
            continue  # a code such as month or rating, not a measured amount with units
        k = min(20, n // 30)
        vals = np.abs(s[c].to_numpy(dtype=float))
        chunks = np.array_split(np.arange(n), k)
        med = np.array([np.median(vals[ix]) for ix in chunks])
        best = None
        for i in range(k - 1):
            a, b = med[i], med[i + 1]
            if a <= 0 or b <= 0:
                continue
            r = max(a, b) / min(a, b)
            p = math.log10(r)
            if r >= 8 and abs(p - round(p)) < 0.2:
                cut = chunks[i + 1][0]
                before, after = np.median(vals[:cut]), np.median(vals[cut:])
                if before > 0 and after > 0:
                    r2 = after / before if b > a else before / after
                    if r2 >= 5 and (best is None or r > best[0]):
                        best = (r, cut, b > a)
        if best:
            r, cut, up = best
            when = s[time_col].iloc[cut]
            if isinstance(when, pd.Timestamp) and when == when.normalize():
                when = when.date()
            moved = f"typical magnitude {'jumps' if up else 'drops'} about x{r:.0f} around {when} and stays there"
            verdict = _per_count_verdict(df, order, s.index[:cut], s.index[cut:], c, r, ctx, skip - {ctx["target"]})
            if verdict is None:
                sev, msg = "high", (
                    f"{moved}; a unit change (dollars->cents, seconds->ms, thousands->units) or a real change in level. "
                    "No count column to compare against; check which"
                )
            elif verdict[0] == "unit":
                sev, msg = "high", (
                    f"{moved}, but '{verdict[1]}' does not, so the ratio of '{c}' to '{verdict[1]}' jumps about x{verdict[2]:.0f}; "
                    "likely a unit change (dollars->cents, seconds->ms, thousands->units)"
                )
            else:
                if (verdict[1], c) in level_pairs:
                    continue  # already reported from the other column's side
                level_pairs.add((c, verdict[1]))
                sev, msg = "medium", (
                    f"{moved}, and '{verdict[1]}' moves by the same factor at the same time (x{verdict[3]:.0f}), so "
                    f"the ratio of '{c}' to '{verdict[1]}' stays level; either volume really changed, or both columns switched units"
                )
            out.append(Issue(sev, "unit_change", c, msg, {"ratio": float(r), "at": when, "compared_with": verdict and verdict[1]}))
    return out


def _is_count(x: pd.Series) -> bool:
    """Whole, non-negative numbers with enough distinct values to be a tally (not a flag, month or code)."""
    v = x.dropna()
    if len(v) < 30 or not _is_numeric(x) or pd.api.types.is_bool_dtype(x):
        return False
    a = v.to_numpy(dtype=float)
    return bool(np.all(a >= 0) and np.all(a == np.round(a)) and v.nunique() > 12)


_COUNT_NAME = re.compile(r"(unit|qty|quantity|count|orders?|txns?|transactions?|items?|visits?|users?|sessions?|volume|n_)", re.I)


def _per_count_verdict(df, order, before_ix, after_ix, c, r, ctx, skip):
    """Compare a jumping column with a count column that tracks it.

    Returns None when no count column tracks it, ("unit", count, per_count_jump, count_jump) when the
    amount per count jumps (the column changed units), or ("level", ...) when the count jumps by the same
    factor and the per-count value stays level (real volume change, or both columns switched units).
    """
    # An amount is compared with a count (revenue per unit). A count has no count to divide by, so it is
    # compared with any column that tracks it: if revenue rose 10x with units, units did not change scale.
    c_is_count = _is_count(df[c])
    cands = []
    for k in df.columns:
        if k == c or k in skip or not _is_numeric(df[k]) or not (_is_count(df[k]) or c_is_count):
            continue
        both = df[[c, k]].dropna()
        if len(both) < 30:
            continue
        rho = spearman(both[c].to_numpy(dtype=float), both[k].to_numpy(dtype=float))
        if not np.isfinite(rho) or rho < 0.3:  # a count that does not rise with the amount says nothing about it
            continue
        cands.append((rho + (0.05 if _COUNT_NAME.search(str(k)) else 0.0), k))
    if not cands:
        return None
    _, k = max(cands, key=lambda t: (t[0], str(t[1])))

    def med(ix, col):
        v = df.loc[ix, col].astype(float)
        return float(np.nanmedian(v)) if v.notna().any() else float("nan")

    def per(ix):
        sub = df.loc[ix, [c, k]].astype(float)
        sub = sub[(sub[k] > 0) & sub[c].notna()]
        return float(np.median(np.abs(sub[c]) / sub[k])) if len(sub) else float("nan")

    kb, ka = med(before_ix, k), med(after_ix, k)
    pb, pa = per(before_ix), per(after_ix)
    if not all(np.isfinite([kb, ka, pb, pa])) or min(kb, ka, pb, pa) <= 0:
        return None
    count_jump = max(ka, kb) / min(ka, kb)
    per_jump = max(pa, pb) / min(pa, pb)
    if per_jump >= max(3.0, r / 3):
        return ("unit", k, per_jump, count_jump)
    if count_jump >= max(3.0, r / 3) and per_jump < 2:
        return ("level", k, per_jump, count_jump)
    return None


def _oof_target_encode(x: pd.Series, y: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    n = len(x)
    folds = np.random.default_rng(seed).integers(0, k, n)
    xs = x.astype(str).to_numpy()
    enc = np.full(n, np.nan)
    prior = float(np.mean(y))
    for f in range(k):
        tr, te = folds != f, folds == f
        if not te.any():
            continue
        g = pd.DataFrame({"x": xs[tr], "y": y[tr]}).groupby("x")["y"].agg(["sum", "count"])
        smooth = (g["sum"] + prior) / (g["count"] + 1)
        enc[te] = pd.Series(xs[te]).map(smooth).fillna(prior).to_numpy()
    return enc


def _bin_majority_lift(x: pd.Series, y_codes: np.ndarray, numeric: bool, k: int = 5, seed: int = 0) -> float:
    """How much better than 'always guess the commonest class' a lookup on this one column does, out of fold.

    Numeric columns are cut into quantile bins; text columns use their own values. 0 = no better than
    guessing, 1 = perfect.
    """
    n = len(y_codes)
    if numeric:
        bins = min(50, max(2, n // 20))
        keys = pd.qcut(x.rank(method="first"), bins, labels=False).to_numpy()
    else:
        keys = pd.factorize(x.astype(str))[0]
    base = np.bincount(y_codes).max() / n
    if base >= 1:
        return float("nan")
    folds = np.random.default_rng(seed).integers(0, k, n)
    correct = 0
    overall = int(np.bincount(y_codes).argmax())
    for f in range(k):
        tr, te = folds != f, folds == f
        if not te.any():
            continue
        tab = pd.crosstab(keys[tr], y_codes[tr])
        best = tab.idxmax(axis=1)
        pred = pd.Series(keys[te]).map(best).fillna(overall).to_numpy()
        correct += int((pred == y_codes[te]).sum())
    acc = correct / n
    return max(0.0, (acc - base) / (1 - base))


def _check_leakage_multiclass(df, ctx, keep, y):
    out = []
    target = ctx["target"]
    y_codes = pd.factorize(y.astype(str))[0]
    for c in df.columns:
        if c == target or c in ctx["id_cols"]:
            continue
        x = df.loc[keep, c]
        ok = x.notna().to_numpy()
        if ok.sum() < 50:
            continue
        xs = x[ok]
        n_unique = _nunique(xs)
        if _is_numeric(xs):
            s = _bin_majority_lift(xs.astype(float), y_codes[ok], numeric=True)
        elif n_unique is not None and 2 <= n_unique <= max(2, 0.5 * len(xs)):
            s = _bin_majority_lift(xs, y_codes[ok], numeric=False)
        else:
            continue
        if math.isnan(s):
            continue
        suspicious_name = bool(_POST_OUTCOME_TOKENS.search(str(c)))
        if s >= 0.9 or (s >= 0.8 and suspicious_name):
            sev, why = "high", "on its own almost determines"
        elif s >= 0.7:
            sev, why = "medium", "on its own strongly predicts"
        else:
            continue
        out.append(
            Issue(
                sev,
                "leakage",
                c,
                f"{c!r} {why} {target!r} ({s:.0%} of the way from guessing the commonest class to perfect); "
                "check it is not part of how the target was defined or recorded",
                {"score": s, "via": "value"},
            )
        )
    return out


def _check_leakage(df, ctx):
    out = []
    target = ctx["target"]
    if target is None or target not in df.columns:
        return out
    y_all = df[target]
    keep = y_all.notna()
    y = y_all[keep]
    try:
        uniq = pd.unique(y)
    except TypeError:
        return out  # the target holds lists/dicts: nothing to compare a column against
    if len(uniq) == 2:
        pos = sorted(uniq, key=str)[1]
        yv = (y == pos).to_numpy().astype(float)
        binary = True
    elif _is_numeric(y) and len(uniq) > 20:
        yv = y.to_numpy(dtype=float)
        binary = False
    elif 3 <= len(uniq) <= 50:
        return _check_leakage_multiclass(df, ctx, keep, y)
    else:
        return out

    def score(x: np.ndarray, yy: np.ndarray) -> float:
        if binary:
            a = auc_score(x, yy)
            return max(a, 1 - a) if not math.isnan(a) else float("nan")
        r = spearman(x, yy)
        return abs(r) if not math.isnan(r) else float("nan")

    metric = "AUC" if binary else "|Spearman|"
    for c in df.columns:
        if c == target:
            continue
        x = df.loc[keep, c]
        suspicious_name = bool(_POST_OUTCOME_TOKENS.search(str(c)))
        miss = x.isna().to_numpy()
        if 0.01 < miss.mean() < 0.99:
            s = score(miss.astype(float), yv)
            if s >= 0.9:
                out.append(
                    Issue(
                        "high",
                        "leakage",
                        c,
                        f"whether {c!r} is missing almost determines {target!r} ({metric} {s:.2f}); "
                        "the field is probably filled in only after the outcome",
                        {"score": s, "via": "missingness"},
                    )
                )
                continue
        ok = ~miss
        if ok.sum() < 20:
            continue
        xs, n_unique = x[ok], _nunique(x[ok])
        if _is_numeric(xs) or pd.api.types.is_bool_dtype(xs):
            s = score(xs.to_numpy(dtype=float), yv[ok])
        elif (
            n_unique is not None
            and _is_texty(xs)
            and 2 <= n_unique <= max(2, 0.5 * len(xs))
        ):
            s = score(_oof_target_encode(xs, yv[ok]), yv[ok])
        else:
            continue
        if math.isnan(s):
            continue
        if binary and s < 0.9 and not (_is_numeric(xs) or pd.api.types.is_bool_dtype(xs)):
            # under the score cutoff, one value may still give the answer away
            sure = _certain_category(xs, yv[ok])
            if sure is not None:
                val, cnt, rate = sure
                out.append(
                    Issue(
                        "medium",
                        "leakage",
                        c,
                        f"{c!r} = {val!r} gives away {target!r}: {rate:.0%} across all {cnt:,} such rows; "
                        "check that value is not recorded because of the outcome, or that the outcome is not missing for it",
                        {"score": s, "via": "category", "value": val, "count": cnt},
                    )
                )
                continue
        # AUC starts at 0.5 for no signal and a real predictor (tenure for churn) can reach 0.98, so a yes/no
        # target needs 0.99 for HIGH on the score alone. Spearman for numeric targets keeps 0.97.
        if s >= (0.99 if binary else 0.97) or (s >= 0.9 and suspicious_name):
            sev, why = "high", "almost perfectly predicts"
        elif s >= 0.9:
            sev, why = "medium", "very strongly predicts"
        elif s >= 0.8 and suspicious_name:
            sev, why = "medium", "strongly predicts, and is named like a post-outcome field,"
        else:
            continue
        out.append(
            Issue(
                sev,
                "leakage",
                c,
                f"{c!r} {why} {target!r} on its own ({metric} {s:.2f}); check it is known before the outcome"
                + ("; strong predictors that are known in time also trigger this" if sev == "medium" else ""),
                {"score": s, "via": "value"},
            )
        )
    if not binary:
        # Several columns that predict a numeric target about equally (carat, x, y, z for price) point to a
        # real relationship, not to one leaked field.
        medium = [i for i in out if i.severity == "medium" and i.details.get("via") == "value"]
        scores = [i.details["score"] for i in medium]
        if len(medium) >= 3 and max(scores) - min(scores) <= 0.03:
            for i in medium:
                others = ", ".join(str(j.column) for j in medium if j is not i)
                i.severity = "low"
                i.message = (
                    f"{i.column!r} strongly predicts {target!r} on its own ({metric} {i.details['score']:.2f}), "
                    f"and so do {others} about equally; several equal predictors usually mean a real relationship, "
                    "but check none is computed from the outcome"
                )
    for c in ctx["id_cols"]:
        if c != target and c in df.columns:
            out.append(Issue("low", "id_column", c, "looks like an identifier; exclude it from model features"))
    return out


def _certain_category(x: pd.Series, y: np.ndarray):
    """A value whose rows all share one outcome when that would be very unlikely by chance.

    Cash rides are 0% tipped across 1,800 rows while 64% of rides overall are tipped: out-of-fold
    encoding scores the column a little under the cutoff, but that one value gives the answer away.
    Returns (value, rows, outcome rate) or None.
    """
    g = pd.DataFrame({"x": x.astype(str).to_numpy(), "y": y}).groupby("x")["y"].agg(["mean", "count"])
    n, p = len(y), float(np.mean(y))
    for val, r in g.sort_values("count", ascending=False).iterrows():
        cnt, rate = int(r["count"]), float(r["mean"])
        if cnt < max(30, 0.02 * n) or rate not in (0.0, 1.0):
            continue
        rest = y[x.astype(str).to_numpy() != val]
        if not len(rest):
            continue
        q = float(np.mean(rest))
        # expected rows with the other outcome, at the rest's rate; at least 10 makes "none" meaningful
        if (cnt * q if rate == 0 else cnt * (1 - q)) >= 10:
            return val, cnt, rate
    return None


def _check_sign_and_extremes(df, ctx):
    out = []
    skip = {ctx["target"], *ctx["id_cols"]}
    for c in df.columns:
        if c in skip or not _is_numeric(df[c]):
            continue
        s = df[c].dropna()
        if len(s) < 50:
            continue
        v = s.to_numpy(dtype=float)
        neg, zero, pos = int((v < 0).sum()), int((v == 0).sum()), int((v > 0).sum())
        if pos / len(v) >= 0.9 and neg >= 3:
            out.append(
                Issue(
                    "medium",
                    "sign",
                    c,
                    f"{neg:,} negative values ({neg / len(v):.1%}) in an otherwise positive column (min {v.min():g}); "
                    "often returns, cancellations or adjustments. Sums net them out, but means, medians and models "
                    "mix two kinds of records",
                    {"negative": neg},
                )
            )
        zeros_apart = False
        if zero and pos >= 10:
            vp = v[v > 0]
            p_lo, p_hi = np.quantile(vp, [0.01, 0.99])
            # Same "apart" test as placeholders: the smallest real value sits well above 0 (diamond
            # depths start at 1.07 mm), so a 0 is not the bottom of the data but a missing measurement.
            zeros_apart = float(vp.min()) > 0.1 * (p_hi - p_lo) and float(vp.min()) > 0
        if pos / len(v) >= 0.9 and (zero >= max(3, 0.001 * len(v)) or zeros_apart):
            out.append(
                Issue(
                    "low",
                    "sign",
                    c,
                    f"{zero:,} zero values ({_share(zero, len(v))}) in an otherwise positive column"
                    + (f" whose smallest other value is {v[v > 0].min():g}" if zeros_apart else "")
                    + "; free items, test rows or missing data?",
                    {"zero": zero, "rows_key": hash(np.flatnonzero(df[c].to_numpy() == 0).tobytes())},
                )
            )
        lo, hi = np.quantile(v, [0.01, 0.99])
        scale = max(abs(lo), abs(hi))
        if scale > 0:
            extreme = np.abs(v) > 50 * scale
            why = f"over 50x the 1st-99th percentile range [{lo:g}, {hi:g}]"
            if not extreme.any():
                # A few values far above the next one (58.9 when the rest stop at 10.5) are entry errors
                # too, even when they are not 50x the bulk.
                u = np.unique(np.abs(v))[::-1]
                for j in range(min(5, len(u) - 1)):
                    if u[j + 1] > 0 and u[j] > 3 * u[j + 1] and u[j] > 3 * scale:
                        extreme = np.abs(v) > u[j + 1]
                        why = f"over 3x the next largest value ({u[j + 1]:g})"
                        break
            k = int(extreme.sum())
            if 0 < k <= max(5, 0.001 * len(v)):
                ex = sorted(set(v[extreme].tolist()), key=abs, reverse=True)[:4]
                out.append(
                    Issue(
                        "medium",
                        "extreme",
                        c,
                        f"{k:,} extreme value(s) such as {[f'{x:g}' for x in ex]}, {why}; "
                        "check for entry errors. They can dominate sums and means",
                        {"count": k, "examples": ex},
                    )
                )
    return out


def _check_fractional_scale(df, ctx):
    out = []
    skip = {ctx["target"], *ctx["id_cols"]}
    for c in df.columns:
        if c in skip or not _is_numeric(df[c]) or pd.api.types.is_integer_dtype(df[c]):
            continue
        v = df[c].dropna().to_numpy(dtype=float)
        if len(v) < 50:
            continue
        is_int = np.isclose(v, np.round(v))
        int_levels = np.unique(v[is_int])
        frac = 1 - is_int.mean()
        if not (is_int.mean() >= 0.3 and 0.05 <= frac <= 0.95):
            continue
        # A rating or count scale has at least three consecutive whole-number levels (1-3, 0-4, 1-7, 0-10)
        # and almost every value inside them. Multipliers (1 and 1.12), percentages that happen to hit 0
        # and 5, and coded midpoints (6, 9, 13, 23) are not scales, so in-between values say nothing there.
        n_levels = len(int_levels)
        # Scales start at 0 or 1; whole numbers from 2 to 8 are a measurement recorded at mixed precision
        # (the diabetes cholesterol ratio s4), not answers on a scale.
        consecutive = (
            n_levels >= 3 and int_levels[-1] - int_levels[0] + 1 == n_levels and n_levels <= 11
            and int_levels[0] in (0, 1)
        )
        inside = np.mean((v >= int_levels[0]) & (v <= int_levels[-1])) >= 0.95 if n_levels else False
        if consecutive and inside:
            ex = [f"{x:.3f}".rstrip("0").rstrip(".") for x in pd.unique(v[~is_int])[:3]]
            out.append(
                Issue(
                    "medium",
                    "fractional_scale",
                    c,
                    f"looks like a {len(int_levels)}-level scale {[f'{x:g}' for x in int_levels]} but {frac:.0%} of values "
                    f"fall between levels (e.g. {ex}); typical of synthetic/oversampled rows (SMOTE), averaged answers, or values recorded at mixed precision",
                    {"fractional_share": float(frac), "levels": int_levels.tolist()},
                )
            )
    if len(out) >= 2:
        shares = [i.details["fractional_share"] for i in out]
        out.append(
            Issue(
                "high",
                "synthetic_rows",
                None,
                f"{len(out)} scale columns contain in-between values (up to {max(shares):.0%} of rows); the data probably "
                "includes generated rows. Conclusions about real people, and model scores, may not transfer",
                {"columns": [i.column for i in out]},
            )
        )
    return out


_WHOLE_WORDS = {"total", "gross", "overall", "all", "cumulative", "sum"}
# Qualifiers that make a column a subset of an unqualified or "total" column with the same measure.
_PART_WORDS = {
    "completed", "complete", "cancelled", "canceled", "refunded", "returned", "failed", "successful", "success",
    "paid", "unpaid", "approved", "rejected", "declined", "pending", "delivered", "shipped", "fulfilled",
    "converted", "active", "inactive", "churned", "retained", "valid", "invalid", "missing", "defective",
    "damaged", "net", "used", "unused", "won", "lost", "closed", "open", "resolved", "unresolved",
}
# Words that mean the column is not a count or amount of the same thing, so it cannot be a part.
_NOT_AMOUNT = {
    "pct", "percent", "percentage", "rate", "ratio", "share", "avg", "average", "mean", "median", "per", "index",
    "score", "factor", "multiplier", "rank", "max", "min", "growth", "change", "diff", "delta", "id", "code",
    "date", "year", "month", "day", "target", "expected", "forecast", "predicted", "estimated", "potential", "lag",
}
_FILLER = {"of", "the", "a", "an", "and", "in", "usd", "eur", "gbp", "amount", "value", "number", "num", "no", "n"}


def _name_tokens(name) -> list:
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name)).lower()
    out = []
    for w in re.split(r"[^a-z0-9]+", words):
        if not w:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # units -> unit, preorders -> preorder
        out.append(w)
    return out


def _check_part_whole(df, ctx):
    """A completed, cancelled or refunded amount cannot exceed the total it is part of."""
    num = [c for c in df.columns if _is_numeric(df[c]) and c not in ctx["id_cols"] and c != ctx["target"]]
    toks = {c: _name_tokens(c) for c in num}
    wholes, parts = {}, {}
    for c, t in toks.items():
        ts = set(t)
        if not t or ts & _NOT_AMOUNT:
            continue
        q = ts & _PART_WORDS
        if q and not ts & _WHOLE_WORDS:
            measure = ts - _PART_WORDS - _FILLER
            if measure:
                parts[c] = measure
        elif not q:
            wholes[c] = (ts - _WHOLE_WORDS - _FILLER, bool(ts & _WHOLE_WORDS))
    out = []
    for p, pm in parts.items():
        # The whole is the column whose measure the part's measure falls under: "Total_Preorder_Units" for
        # "Cancelled_Units", or plain "units" for "cancelled_units". Prefer the closest (fewest extra words).
        cands = [(len(wm - pm), w) for w, (wm, is_total) in wholes.items() if (is_total and pm <= wm) or pm == wm]
        if not cands:
            continue
        _, w = min(cands, key=lambda x: (x[0], str(x[1])))
        a, b = df[p].astype(float), df[w].astype(float)
        ok = a.notna() & b.notna()
        if not ok.any():
            continue
        # Relative tolerance: exact counts compare exactly, floats summed in another order do not trip it.
        over = ok & (a > b + 1e-9 * b.abs().clip(lower=1))
        n_over = int(over.sum())
        if not n_over:
            continue
        n_ok = int(ok.sum())
        share = n_over / n_ok
        ratio = float((a[over] / b[over].where(b[over] > 0)).median()) if (b[over] > 0).any() else float("nan")
        how = f"; typically {ratio:,.3g}x the total" if np.isfinite(ratio) and ratio >= 1.5 else ""
        if n_over <= 2:
            rows = "; ".join(f"row {i}: {_plain(df.at[i, p])} vs {_plain(df.at[i, w])}" for i in df.index[over])
            where = f"in {n_over} of {n_ok:,} rows ({rows})"
        else:
            ex = df.loc[over, [p, w]].iloc[0]
            where = f"in {n_over:,} of {n_ok:,} rows ({share:.0%}){how}, e.g. {_plain(ex[p])} vs {_plain(ex[w])}"
        out.append(
            Issue(
                # A part above its whole is impossible, so even one row in a small table is serious.
                "high" if share >= 0.05 or n_ok < 20 else "medium",
                "part_exceeds_whole",
                p,
                f"'{p}' is larger than '{w}' {where}; a part cannot exceed its total, so one of the columns is wrong",
                {"whole": w, "rows": n_over, "share": share, "median_ratio": ratio},
            )
        )
    return out


def _plain(x) -> str:
    """A number as people write it: 15,115,761 or 0.0325, never 1.51158e+07."""
    x = float(x)
    if x == int(x) and abs(x) < 1e15:
        return f"{int(x):,}"
    if abs(x) >= 1000:
        return f"{x:,.1f}"
    return f"{x:.4g}"


CHECKS = {
    "missing": _check_missing,
    "constant": _check_constant,
    "placeholder": _check_sentinels,
    "type": _check_types,
    "duplicates": _check_duplicates,
    "sign": _check_sign_and_extremes,
    "fractional_scale": _check_fractional_scale,
    "part_whole": _check_part_whole,
    "unit_change": _check_unit_shift,
    "leakage": _check_leakage,
}


def scan(
    df: pd.DataFrame,
    target: Optional[str] = None,
    time_col: Optional[str] = None,
    *,
    checks: Optional[Iterable[str]] = None,
    id_columns: Optional[Iterable[str]] = None,
) -> QualityReport:
    """Scan a dataframe for problems that matter before analysis or modelling.

    Parameters
    ----------
    target:
        The column you want to predict or explain. Enables leakage checks. These score one
        column at a time: a target that two columns determine together (a ratio, a sum, an
        XOR) is not caught, and a strong predictor that is known in time can still be flagged.
    time_col:
        A column that orders rows in time. Enables unit-change detection.
    checks:
        Subset of :data:`CHECKS` to run (default: all).
    id_columns:
        Columns that identify rows. Detected automatically when omitted.
    """
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    n_cols = df.shape[1]
    names = as_list(checks) if checks is not None else list(CHECKS)
    unknown = set(names) - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; choose from {sorted(CHECKS)}")
    for col in (target, time_col):
        if col is not None and col not in df.columns:
            raise KeyError(f"column {col!r} not in dataframe")
    issues: list[Issue] = []
    repeated = df.columns[df.columns.duplicated()].tolist()
    if repeated:
        labels = sorted({str(c) for c in repeated})
        issues.append(
            Issue(
                "medium",
                "duplicate_columns",
                None,
                f"column name(s) {labels} appear more than once; df[name] returns a DataFrame instead of a column, "
                "so only the first copy of each repeated name was scanned",
                {"columns": labels},
            )
        )
        df = df.loc[:, ~df.columns.duplicated()]
    ctx = {
        "target": target,
        "time_col": time_col,
        "id_cols": as_list(id_columns) if id_columns is not None else [c for c in _id_like(df) if c not in (target, time_col)],
    }
    for name in names:
        issues.extend(CHECKS[name](df, ctx))
    return QualityReport(_merge_repeats(issues), len(df), n_cols)


# --------------------------------------------------------------------------- user-declared rules


@dataclass
class RuleReport:
    """Result of :func:`check_rules`: one entry per rule, with rows matched, broken and unknown."""

    rules: list
    _broken: dict = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return all(r["broken"] == 0 and r["matched"] > 0 for r in self.rules)

    def broken_rows(self, rule) -> pd.DataFrame:
        """The rows that break ``rule`` (its text, or its position in the list)."""
        key = self.rules[rule]["rule"] if isinstance(rule, int) else rule
        return self._broken[key]

    def summary(self) -> str:
        lines = [f"RuleReport: {len(self.rules)} user-declared rule(s), "
                 f"{sum(r['broken'] > 0 for r in self.rules)} broken, {sum(r['matched'] == 0 for r in self.rules)} matched no rows"]
        for r in self.rules:
            if r["matched"] == 0:
                mark, msg = "??", "no row matched the condition, so this rule checked nothing"
            elif r["broken"]:
                mark, msg = "!!", f"broken in {r['broken']:,} of {r['matched']:,} matching rows ({r['broken'] / r['matched']:.1%})"
            else:
                mark, msg = "ok", f"holds in all {r['matched']:,} matching rows"
            if r["unknown"]:
                msg += f"; {r['unknown']:,} more row(s) have a missing value in a column the rule uses and were not checked"
            lines.append(f"  {mark} {r['rule']}: {msg}")
        return "\n".join(lines)

    __str__ = summary


def check_rules(df: pd.DataFrame, rules) -> RuleReport:
    """Check rules you declare about how columns relate. Nothing is inferred.

    ``rules`` is a dict ``{condition: requirement}`` ("if the retailer is the
    PlayStation Store, the platform must be PlayStation 5"), or a list whose items
    are such ``(condition, requirement)`` pairs or a single requirement string that
    must hold on every row. Both sides are **pandas expressions** run with
    ``DataFrame.eval``, so they can use column names, comparisons, ``&``, ``|``,
    ``~`` and backquoted names with spaces::

        tf.check_rules(df, {
            "retailer == 'PlayStation Store'": "platform == 'PlayStation 5'",
            "status == 'refunded'": "refund_amount > 0",
        })
        tf.check_rules(df, ["completed <= total"])

    For each rule the report gives how many rows the condition matched (a rule that
    matches nothing has checked nothing, and is not shown as a pass), how many of
    those break the requirement, and how many were skipped because a column the rule
    uses is missing. :meth:`RuleReport.broken_rows` returns the offending rows.
    """
    items = list(rules.items()) if isinstance(rules, dict) else [r if isinstance(r, tuple) else (None, r) for r in rules]
    names = sorted(map(str, df.columns), key=len, reverse=True)
    out, broken = [], {}
    for cond, req in items:
        text = f"if {cond} then {req}" if cond else str(req)

        def ev(expr):
            try:
                v = df.eval(expr, engine="python")
            except Exception as exc:
                raise ValueError(f"could not evaluate {expr!r} as a pandas expression: {exc}") from exc
            v = pd.Series(v, index=df.index) if np.ndim(v) == 0 else pd.Series(np.asarray(v), index=df.index)
            return v

        used = [c for c in names if re.search(rf"(?<![\w`]){re.escape(c)}(?![\w`])|`{re.escape(c)}`", f"{cond or ''} {req}")]
        unknown = df[used].isna().any(axis=1) if used else pd.Series(False, index=df.index)
        c = ev(cond).fillna(False).astype(bool) if cond else pd.Series(True, index=df.index)
        r = ev(req).fillna(False).astype(bool)
        scope = c & ~unknown
        bad = scope & ~r
        broken[text] = df[bad]
        out.append({"rule": text, "matched": int(scope.sum()), "broken": int(bad.sum()),
                    "unknown": int((c & unknown).sum() if cond else unknown.sum())})
    return RuleReport(out, broken)
