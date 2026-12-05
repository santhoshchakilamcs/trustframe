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

from ._util import auc_score, spearman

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
            if len(nn) == n and nn.nunique() == n:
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
            out.append(Issue("low", "constant", c, f"every row has the same value ({val!r}); carries no information"))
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
                if v < lo or v > hi:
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
                        {"numeric_share": share},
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
            out.append(
                Issue(
                    "medium",
                    "duplicates",
                    None,
                    f"{dup_wo_id - exact:,} rows are identical apart from their ID column(s) {ids}; possible double entry",
                    {"count": dup_wo_id - exact, "id_columns": ids},
                )
            )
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


def _check_unit_shift(df, ctx):
    out = []
    time_col = ctx["time_col"]
    if time_col is None or time_col not in df.columns:
        return out
    order = df[time_col].sort_values(kind="mergesort").index
    skip = {time_col, ctx["target"], *ctx["id_cols"]}
    for c in df.columns:
        if c in skip or not _is_numeric(df[c]):
            continue
        s = df.loc[order, [c, time_col]].dropna()
        n = len(s)
        if n < 60:
            continue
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
            out.append(
                Issue(
                    "high",
                    "unit_change",
                    c,
                    f"typical magnitude {'jumps' if up else 'drops'} about x{r:.0f} around {when} and stays there; "
                    "possible unit change (dollars->cents, seconds->ms, thousands->units)",
                    {"ratio": float(r), "at": when},
                )
            )
    return out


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
        if _is_numeric(xs):
            s = _bin_majority_lift(xs.astype(float), y_codes[ok], numeric=True)
        elif 2 <= xs.nunique() <= max(2, 0.5 * len(xs)):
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
    uniq = pd.unique(y)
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
        xs = x[ok]
        if _is_numeric(xs) or pd.api.types.is_bool_dtype(xs):
            s = score(xs.to_numpy(dtype=float), yv[ok])
        elif _is_texty(xs) and 2 <= xs.nunique() <= max(2, 0.5 * len(xs)):
            s = score(_oof_target_encode(xs, yv[ok]), yv[ok])
        else:
            continue
        if math.isnan(s):
            continue
        if s >= 0.97 or (s >= 0.9 and suspicious_name):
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
                f"{c!r} {why} {target!r} on its own ({metric} {s:.2f}); check it is known before the outcome",
                {"score": s, "via": "value"},
            )
        )
    for c in ctx["id_cols"]:
        if c != target and c in df.columns:
            out.append(Issue("low", "id_column", c, "looks like an identifier; exclude it from model features"))
    return out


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
        if pos / len(v) >= 0.9 and zero >= max(3, 0.001 * len(v)):
            out.append(
                Issue(
                    "low",
                    "sign",
                    c,
                    f"{zero:,} zero values ({zero / len(v):.1%}) in an otherwise positive column; free items, test rows or missing data?",
                    {"zero": zero},
                )
            )
        lo, hi = np.quantile(v, [0.01, 0.99])
        scale = max(abs(lo), abs(hi))
        if scale > 0:
            extreme = np.abs(v) > 50 * scale
            k = int(extreme.sum())
            if 0 < k <= max(5, 0.001 * len(v)):
                ex = sorted(set(v[extreme].tolist()), key=abs, reverse=True)[:4]
                out.append(
                    Issue(
                        "medium",
                        "extreme",
                        c,
                        f"{k:,} extreme value(s) such as {[f'{x:g}' for x in ex]}, over 50x the 1st-99th percentile range "
                        f"[{lo:g}, {hi:g}]; check for entry errors. They can dominate sums and means",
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
        if is_int.mean() >= 0.3 and len(int_levels) <= 10 and 0.05 <= frac <= 0.95:
            ex = [f"{x:.3f}".rstrip("0").rstrip(".") for x in pd.unique(v[~is_int])[:3]]
            out.append(
                Issue(
                    "medium",
                    "fractional_scale",
                    c,
                    f"looks like a {len(int_levels)}-level scale {[f'{x:g}' for x in int_levels]} but {frac:.0%} of values "
                    f"fall between levels (e.g. {ex}); typical of synthetic/oversampled rows (SMOTE) or averaged answers",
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


CHECKS = {
    "missing": _check_missing,
    "constant": _check_constant,
    "placeholder": _check_sentinels,
    "type": _check_types,
    "duplicates": _check_duplicates,
    "sign": _check_sign_and_extremes,
    "fractional_scale": _check_fractional_scale,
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
        The column you want to predict or explain. Enables leakage checks.
    time_col:
        A column that orders rows in time. Enables unit-change detection.
    checks:
        Subset of :data:`CHECKS` to run (default: all).
    id_columns:
        Columns that identify rows. Detected automatically when omitted.
    """
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    names = list(checks) if checks is not None else list(CHECKS)
    unknown = set(names) - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; choose from {sorted(CHECKS)}")
    for col in (target, time_col):
        if col is not None and col not in df.columns:
            raise KeyError(f"column {col!r} not in dataframe")
    ctx = {
        "target": target,
        "time_col": time_col,
        "id_cols": list(id_columns) if id_columns is not None else [c for c in _id_like(df) if c not in (target, time_col)],
    }
    issues: list[Issue] = []
    for name in names:
        issues.extend(CHECKS[name](df, ctx))
    return QualityReport(issues, len(df), df.shape[1])
