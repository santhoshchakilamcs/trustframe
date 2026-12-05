"""Workspace: upload your own CSV once, then run every trustframe tool on it.

Routes live under /workspace. Uploaded data stays in memory only (the last few uploads),
and is gone when the server stops.
"""
from __future__ import annotations

import html
import io
import re
import time
import traceback
import uuid
from collections import OrderedDict
from typing import Optional
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse

import trustframe as tf

router = APIRouter(prefix="/workspace", include_in_schema=False)

MAX_WORKSPACES = 4
WORKSPACES: "OrderedDict[str, dict]" = OrderedDict()

TOOLS = [
    ("overview", "Overview"),
    ("scan", "Quality scan"),
    ("audit", "Audit a cleaning recipe"),
    ("explain", "Why did a metric change?"),
    ("uncertainty", "Error bars"),
    ("causal", "Causal effect"),
    ("parity", "pandas vs Polars vs SQL"),
    ("report", "Report + verify"),
]


# --------------------------------------------------------------------------- loading


def _read_csv(raw: bytes) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False)
        except UnicodeDecodeError as exc:
            last = exc
    raise last  # pragma: no cover


def _detect_dates(df: pd.DataFrame) -> list:
    found = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found.append(c)
            continue
        if s.dtype != object and not pd.api.types.is_string_dtype(s):
            continue
        sample = s.dropna().astype(str).head(500)
        if len(sample) < 5 or not sample.str.contains(r"\d").all():
            continue
        if not sample.str.contains(r"[-/:]").mean() > 0.9:
            continue
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() > 0.95:
            found.append(c)
    for c in found:
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            try:
                df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")
            except (TypeError, ValueError):
                df[c] = pd.to_datetime(df[c], errors="coerce")
    return found


def _profile(df: pd.DataFrame, dates: list) -> dict:
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    nunique = {c: int(df[c].nunique(dropna=True)) for c in df.columns}
    categorical = [c for c in df.columns if c not in numeric and c not in dates and 2 <= nunique[c] <= 5000]
    categorical += [c for c in numeric if 2 <= nunique[c] <= 30]
    binary = [c for c in df.columns if nunique[c] == 2]
    return {"numeric": numeric, "categorical": categorical, "dates": dates, "binary": binary, "nunique": nunique}


def get_ws(wid: str) -> dict:
    if wid not in WORKSPACES:
        raise HTTPException(404, "This workspace is gone (the server restarted or newer uploads replaced it). Upload the file again from the home page.")
    WORKSPACES.move_to_end(wid)
    return WORKSPACES[wid]


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df = _read_csv(raw)
    except Exception as exc:
        raise HTTPException(400, f"Could not read that file as CSV: {exc}")
    if df.empty:
        raise HTTPException(400, "The file has no rows.")
    dates = _detect_dates(df)
    wid = uuid.uuid4().hex[:10]
    WORKSPACES[wid] = {"name": file.filename or "upload.csv", "df": df, "profile": _profile(df, dates), "created": time.time()}
    while len(WORKSPACES) > MAX_WORKSPACES:
        WORKSPACES.popitem(last=False)
    return RedirectResponse(f"/workspace/{wid}/overview", status_code=303)


# --------------------------------------------------------------------------- page helpers

CSS = """
body{font-family:system-ui,-apple-system,sans-serif;margin:0;color:#1f2328;line-height:1.5}
header{background:#0d1117;color:#fff;padding:.7rem 1.2rem}header a{color:#9ecbff}
nav{display:flex;flex-wrap:wrap;gap:.3rem;padding:.6rem 1.2rem;border-bottom:1px solid #d0d7de;background:#f6f8fa}
nav a{padding:.25rem .7rem;border-radius:1rem;text-decoration:none;color:#1f2328;font-size:.9rem}
nav a.on{background:#0969da;color:#fff}
main{max-width:70rem;margin:0 auto;padding:1rem 1.2rem 3rem}
pre{background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;padding:.8rem;overflow:auto;font-size:.82rem;line-height:1.45}
form.tool{border:1px solid #d0d7de;border-radius:8px;padding:.8rem 1rem;margin:.6rem 0 1rem;display:grid;grid-template-columns:repeat(auto-fill,minmax(15rem,1fr));gap:.6rem 1rem}
form.tool label{font-size:.82rem;color:#57606a;display:flex;flex-direction:column;gap:.15rem}
form.tool .wide{grid-column:1/-1}
select,input,textarea,button{font-size:.92rem;padding:.25rem .35rem}
button{background:#1f883d;color:#fff;border:0;border-radius:6px;padding:.4rem 1rem;cursor:pointer;justify-self:start}
table.cols{border-collapse:collapse;font-size:.85rem;width:100%}table.cols td,table.cols th{border-bottom:1px solid #eaeef2;padding:.25rem .5rem;text-align:left}
.hint{color:#57606a;font-size:.9rem}.err{background:#ffebe9;border:1px solid #ff8182;border-radius:6px;padding:.7rem}
.card{border:1px solid #d0d7de;border-radius:8px;padding:.6rem 1rem;margin:.5rem 0}
"""


def layout(ws: dict, wid: str, tool: str, body: str) -> HTMLResponse:
    df = ws["df"]
    nav = "".join(f"<a class='{'on' if t == tool else ''}' href='/workspace/{wid}/{t}'>{label}</a>" for t, label in TOOLS)
    head = (f"<header><a href='/'>trustframe playground</a> &nbsp;/&nbsp; <b>{html.escape(ws['name'])}</b> "
            f"&nbsp;<span style='color:#8b949e'>{df.shape[0]:,} rows x {df.shape[1]} columns</span></header>")
    return HTMLResponse(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(ws['name'])}</title>"
                        f"<style>{CSS}</style></head><body>{head}<nav>{nav}</nav><main>{body}</main></body></html>")


def esc(x) -> str:
    return html.escape(str(x))


def select(name: str, options: list, chosen=None, *, blank: Optional[str] = None, multiple: bool = False, size: int = 6) -> str:
    chosen_set = set(chosen if isinstance(chosen, list) else [chosen]) if chosen is not None else set()
    opts = f"<option value=''>{esc(blank)}</option>" if blank is not None else ""
    opts += "".join(f"<option value='{esc(o)}' {'selected' if str(o) in {str(c) for c in chosen_set} else ''}>{esc(o)}</option>" for o in options)
    multi = f" multiple size='{min(size, max(len(options), 2))}'" if multiple else ""
    return f"<select name='{name}'{multi}>{opts}</select>"


def form(fields: list, button: str = "Run") -> str:
    return "<form class='tool' method='get'>" + "".join(fields) + f"<button type='submit' class='wide'>{button}</button></form>"


def field(label: str, control: str, wide: bool = False) -> str:
    return f"<label class='{'wide' if wide else ''}'>{esc(label)}{control}</label>"


def pre(text: str) -> str:
    return f"<pre>{esc(text)}</pre>"


def code_block(code: str) -> str:
    return f"<details><summary class='hint'>Code that ran</summary>{pre(code)}</details>"


def error_box(exc: Exception) -> str:
    return f"<div class='err'><b>{esc(type(exc).__name__)}:</b> {esc(exc)}</div>"


def qp(request: Request, name: str, default=None):
    v = request.query_params.get(name)
    return default if v in (None, "") else v


def qlist(request: Request, name: str) -> list:
    return [v for v in request.query_params.getlist(name) if v != ""]


def ran(request: Request) -> bool:
    return bool(request.query_params)


# --------------------------------------------------------------------------- shared metric/period logic


def metric_series(df: pd.DataFrame, mode: str, a: Optional[str], b: Optional[str]) -> tuple[pd.Series, str]:
    if mode == "count":
        return pd.Series(1.0, index=df.index), "rows"
    if mode == "product":
        if not a or not b:
            raise ValueError("pick both columns for a product metric")
        return pd.to_numeric(df[a], errors="coerce") * pd.to_numeric(df[b], errors="coerce"), f"{a} x {b}"
    if not a:
        raise ValueError("pick a metric column")
    return pd.to_numeric(df[a], errors="coerce"), a


def period_series(df: pd.DataFrame, col: str, gran: str) -> pd.Series:
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        freq = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}[gran]
        return s.dt.to_period(freq).astype(str).where(s.notna())
    return s.astype(str).where(s.notna())


def default_periods(periods: pd.Series, dates: Optional[pd.Series] = None, gran: Optional[str] = None):
    """Labels in order, plus a default (before, after) pair that skips a partial last period."""
    counts = periods.value_counts().sort_index()
    labels = list(counts.index)
    if len(labels) < 2:
        return labels, None, None, "need at least two periods"
    partial = False
    note = ""
    if dates is not None and gran is not None:
        try:
            freq = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}[gran]
            last = pd.Period(labels[-1], freq=freq)
            span = (last.end_time - last.start_time).total_seconds()
            covered = (dates.max() - last.start_time).total_seconds() / span if span else 1.0
            if covered < 0.9:
                partial = True
                note = (f"The data ends on {dates.max():%Y-%m-%d}, so the last period ({labels[-1]}) covers only {covered:.0%} "
                        "of its length. Comparing it with a full period would look like a collapse, so the default "
                        "compares the two complete periods before it.")
        except Exception:
            pass
    elif len(labels) >= 3 and counts.iloc[-1] < 0.5 * counts.iloc[:-1].median():
        partial = True
        note = (f"The last period ({labels[-1]}) has only {counts.iloc[-1]:,} rows vs a typical {int(counts.iloc[:-1].median()):,}; "
                "it looks partial, so the default compares the two periods before it.")
    cand = labels[:-1] if partial and len(labels) >= 3 else labels
    return labels, cand[-2], cand[-1], note



_ADDITIVE = re.compile(r"(amount|revenue|sales|total|qty|quantity|units|count|spend|cost|value|volume|orders|sessions|visits|clicks)", re.I)


def default_agg(mode: str, a: Optional[str]) -> str:
    """Sum things that add up (revenue, quantities, counts); average everything else (age, price, rating)."""
    if mode in ("product", "count"):
        return "sum"
    return "sum" if a and _ADDITIVE.search(str(a)) and not re.search(r"(price|rate|avg|mean|ratio|pct|percent)", str(a), re.I) else "mean"


def run_explain(df, mode, a, b, agg, periods, before, after, dims):
    m, mname = metric_series(df, mode, a, b)
    work = pd.DataFrame({"__metric": m, "__period": periods})
    for d in dims:
        work[d] = df[d]
    if agg == "mean" and mode != "count":
        work = work[work["__metric"].notna()]
        work["__one"] = 1.0
        exp = tf.explain_change(work, ("__metric", "__one"), by=dims, period_col="__period", before=before, after=after)
        label = f"average {mname}"
    else:
        exp = tf.explain_change(work, "__metric", by=dims, period_col="__period", before=before, after=after,
                                agg="count" if mode == "count" else "sum")
        label = "number of rows" if mode == "count" else f"total {mname}"
    exp.metric = label
    return exp, label, m


# --------------------------------------------------------------------------- tools


@router.get("/{wid}", response_class=HTMLResponse)
def ws_root(wid: str):
    get_ws(wid)
    return RedirectResponse(f"/workspace/{wid}/overview")


@router.get("/{wid}/overview", response_class=HTMLResponse)
def overview(wid: str):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    rows = []
    for c in df.columns:
        s = df[c]
        kind = "date" if c in prof["dates"] else "number" if c in prof["numeric"] else "text"
        ex = s.dropna().iloc[0] if s.notna().any() else ""
        rows.append(f"<tr><td><b>{esc(c)}</b></td><td>{kind}</td><td>{s.isna().mean():.1%}</td>"
                    f"<td>{prof['nunique'][c]:,}</td><td>{esc(str(ex)[:40])}</td></tr>")
    tools = "".join(f"<div class='card'><a href='/workspace/{wid}/{t}'><b>{label}</b></a> <span class='hint'>{esc(desc)}</span></div>"
                    for (t, label), desc in zip(TOOLS[1:], [
                        "find leakage, placeholders, sign problems, extreme values, duplicates, unit changes",
                        "run dropna / dedupe / filters under audit and see what each step silently removes",
                        "pick a metric and two periods; see which segments drove the change",
                        "confidence intervals for averages, medians and rates, overall and by group",
                        "estimate the effect of a condition on an outcome, with assumptions and checks",
                        "compute one aggregate in pandas, Polars and DuckDB and diff the answers",
                        "a report whose numbers come from your data, plus a checker for written summaries",
                    ]))
    body = (f"<h2>Columns</h2><table class='cols'><tr><th>column</th><th>read as</th><th>missing</th><th>distinct</th><th>example</th></tr>"
            f"{''.join(rows)}</table>"
            + (f"<p class='hint'>Date columns detected and parsed: {esc(', '.join(prof['dates']))}</p>" if prof["dates"] else "")
            + f"<h2>Tools</h2>{tools}<h2>First rows</h2><div style='overflow:auto'>{df.head(8).to_html(index=False, classes='cols')}</div>")
    return layout(ws, wid, "overview", body)


@router.get("/{wid}/scan", response_class=HTMLResponse)
def scan(wid: str, request: Request):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    target = qp(request, "target")
    time_col = qp(request, "time_col", prof["dates"][0] if prof["dates"] and not ran(request) else None)
    f = form([
        field("Target column (optional: what you'd predict; enables leakage checks)", select("target", list(df.columns), target, blank="(none)")),
        field("Time column (optional: enables unit-change checks)", select("time_col", list(df.columns), time_col, blank="(none)")),
    ], "Scan")
    t0 = time.time()
    try:
        rep = tf.scan(df, target=target, time_col=time_col)
        out = pre(str(rep)) + f"<p class='hint'>{time.time() - t0:.1f}s</p>"
    except Exception as exc:
        out = error_box(exc)
    code = f"report = tf.scan(df, target={target!r}, time_col={time_col!r})\nprint(report)"
    return layout(ws, wid, "scan", "<h2>Quality scan</h2>" + f + out + code_block(code))


@router.get("/{wid}/audit", response_class=HTMLResponse)
def audit(wid: str, request: Request):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    first = not ran(request)
    do_dropna = first or qp(request, "dropna") == "on"
    subset = qlist(request, "subset")
    do_dedupe = first or qp(request, "dedupe") == "on"
    default_q = f"{prof['numeric'][0]} > 0" if prof["numeric"] else ""
    query = qp(request, "query", default_q if first else "")
    query2 = qp(request, "query2", "")
    track = qp(request, "track", prof["numeric"][0] if prof["numeric"] else None)
    f = form([
        field("dropna()", f"<span><input type='checkbox' name='dropna' {'checked' if do_dropna else ''}> drop rows with any missing value</span>"),
        field("...only considering these columns (optional)", select("subset", list(df.columns), subset, multiple=True)),
        field("drop_duplicates()", f"<span><input type='checkbox' name='dedupe' {'checked' if do_dedupe else ''}> drop exact duplicate rows</span>"),
        field("Filter 1: df.query(...)", f"<input name='query' value='{esc(query)}' placeholder=\"Quantity > 0\">"),
        field("Filter 2: df.query(...)", f"<input name='query2' value='{esc(query2)}' placeholder=\"Country == 'France'\">"),
        field("Track the total of this column through the steps", select("track", prof["numeric"], track, blank="(none)")),
    ], "Run under audit")
    steps, code = [], ["with tf.audit() as log:", "    out = df"]
    try:
        with tf.audit(warn=False) as log:
            cur = df
            if do_dropna:
                cur = cur.dropna(subset=subset or None)
                code.append(f"    out = out.dropna({'subset=' + repr(subset) if subset else ''})")
                steps.append(("dropna", cur))
            if do_dedupe:
                cur = cur.drop_duplicates()
                code.append("    out = out.drop_duplicates()")
                steps.append(("drop_duplicates", cur))
            for q in (query, query2):
                if q:
                    cur = cur.query(q)
                    code.append(f"    out = out.query({q!r})")
                    steps.append((f"query {q}", cur))
        lines = [str(log), ""]
        if track:
            lines.append(f"Total of {track!r} at each step:")
            lines.append(f"  {'start':<40} {df[track].sum():>18,.2f}   rows {len(df):>10,}")
            for name, frame in steps:
                lines.append(f"  {name[:40]:<40} {frame[track].sum():>18,.2f}   rows {len(frame):>10,}")
        out = pre("\n".join(lines))
    except Exception as exc:
        out = error_box(exc)
    body = ("<h2>Audit a cleaning recipe</h2><p class='hint'>Each step runs inside <code>tf.audit()</code>, which records rows in/out "
            "and warns when a step removes far more than you might expect, or a filter matches nothing (with a hint when the "
            "value differs only by case).</p>" + f + out + code_block("\n".join(code) + "\nprint(log)"))
    return layout(ws, wid, "audit", body)


def _metric_fields(df, prof, request, first):
    num = prof["numeric"]
    mode = qp(request, "mode", "product" if len(num) >= 2 and _looks_like_price_qty(num) else ("column" if num else "count"))
    a = qp(request, "a", _guess(num, ["quantity", "qty", "units"]) if mode == "product" else (num[0] if num else None))
    b = qp(request, "b", _guess(num, ["price", "unitprice", "cost"]) if mode == "product" else None)
    fields = [
        field("Metric", select("mode", ["column", "product", "count"], mode)),
        field("Column (or first factor)", select("a", num, a, blank="(choose)")),
        field("Second factor (for product, e.g. Quantity x UnitPrice = revenue)", select("b", num, b, blank="(none)")),
    ]
    return mode, a, b, fields


def _guess(cols, words):
    for w in words:
        for c in cols:
            if w in str(c).lower():
                return c
    return cols[0] if cols else None


def _looks_like_price_qty(num):
    low = [str(c).lower() for c in num]
    return any("price" in c or "cost" in c for c in low) and any("quant" in c or "qty" in c or "units" in c for c in low)


def _period_fields(df, prof, request, first):
    candidates = prof["dates"] + [c for c in prof["categorical"] if c not in prof["dates"] and prof["nunique"][c] <= 200]
    pcol = qp(request, "pcol", candidates[0] if candidates else None)
    gran = qp(request, "gran", "month")
    return pcol, gran, candidates


@router.get("/{wid}/explain", response_class=HTMLResponse)
def explain(wid: str, request: Request):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    first = not ran(request)
    mode, a, b, mfields = _metric_fields(df, prof, request, first)
    pcol, gran, pcands = _period_fields(df, prof, request, first)
    agg = qp(request, "agg", default_agg(mode, a))
    if not pcol:
        return layout(ws, wid, "explain", "<h2>Why did a metric change?</h2><div class='err'>No date or low-cardinality column to define periods.</div>")
    periods = period_series(df, pcol, gran)
    labels, d_before, d_after, note = default_periods(periods, df[pcol] if pcol in prof['dates'] else None, gran)
    before = qp(request, "before", d_before)
    after = qp(request, "after", d_after)
    if before not in labels:
        before = d_before
    if after not in labels:
        after = d_after
    dim_cands = [c for c in prof["categorical"] if c != pcol]
    dims = qlist(request, "by") or sorted(dim_cands, key=lambda c: prof["nunique"][c])[:2]
    f = form(mfields + [
        field("Aggregate (sum things that add up, average the rest)", select("agg", ["sum", "mean"], agg)),
        field("Compare periods or groups of", select("pcol", pcands, pcol)),
        field("Granularity (date columns)", select("gran", ["day", "week", "month", "quarter", "year"], gran)),
        field("Before", select("before", labels, before)),
        field("After", select("after", labels, after)),
        field("Break down by (hold Cmd/Ctrl for several)", select("by", dim_cands, dims, multiple=True, size=8), wide=True),
    ], "Explain")
    try:
        exp, mname, _ = run_explain(df, mode, a, b, agg, periods, before, after, dims)
        cols = [c for c in ["dimension", "segment", "before", "after", "rate_effect", "mix_effect", "contribution", "share_of_change"] if c in exp.segments.columns]
        top = exp.top(15)[cols].copy()
        text = str(exp)
        out = (("<p class='hint'>" + esc(note) + "</p>") if note and (first or after == labels[-1]) else "") + pre(text) + \
            "<h3>Top 15 segments</h3>" + top.to_html(index=False, classes="cols", float_format=lambda x: f"{x:,.2f}")
    except Exception as exc:
        out = error_box(exc)
    code = (f"df['metric'] = {('df[' + repr(a) + '] * df[' + repr(b) + ']') if mode == 'product' else ('1' if mode == 'count' else 'df[' + repr(a) + ']')}\n"
            f"df['period'] = {('df[' + repr(pcol) + '].dt.to_period(' + repr(gran[0].upper()) + ').astype(str)') if pcol in prof['dates'] else 'df[' + repr(pcol) + ']'}\n"
            f"exp = tf.explain_change(df, 'metric', by={dims!r}, period_col='period', before={before!r}, after={after!r}{', agg=' + repr(agg) if agg != 'sum' else ''})\nprint(exp)")
    return layout(ws, wid, "explain", "<h2>Why did a metric change?</h2>" + f + out + code_block(code))


@router.get("/{wid}/uncertainty", response_class=HTMLResponse)
def uncertainty(wid: str, request: Request):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    num = prof["numeric"]
    col = qp(request, "col", num[0] if num else None)
    by = qp(request, "by", None)
    rate_col = qp(request, "rate_col", prof["binary"][0] if prof["binary"] else None)
    f = form([
        field("Numeric column", select("col", num, col)),
        field("Group by (optional)", select("by", prof["categorical"], by, blank="(none)")),
        field("Two-valued column for a rate (optional)", select("rate_col", prof["binary"], rate_col, blank="(none)")),
    ], "Compute")
    lines = []
    try:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        lines.append(f"{col}: n={len(s):,}")
        lines.append(f"  mean    {tf.mean_ci(s)}")
        sample = s.sample(min(len(s), 20000), random_state=0) if len(s) > 20000 else s
        note = f" (bootstrap on a random 20,000-row sample of {len(s):,})" if len(s) > 20000 else ""
        lines.append(f"  median  {tf.bootstrap_ci(sample, np.median, n_resamples=1000)}{note}")
        if len(s) and abs(s.mean() - s.median()) > s.std() / 2:
            lines.append("  note: the mean and median are far apart - skew or extreme values; report the median or trim outliers")
        if by:
            lines.append(f"\nMean {col} by {by} (largest 15 groups):")
            g = df[[by, col]].dropna()
            for k in g[by].value_counts().head(15).index:
                v = pd.to_numeric(g.loc[g[by] == k, col], errors="coerce").dropna()
                if len(v) >= 2:
                    iv = tf.mean_ci(v)
                    flag = "   <- wide: few rows" if iv.width > abs(iv.estimate) and len(v) < 100 else ""
                    lines.append(f"  {str(k)[:28]:<28} n={len(v):>8,}  {iv}{flag}")
        if rate_col:
            vals = sorted(df[rate_col].dropna().unique(), key=str)
            hit = int((df[rate_col] == vals[-1]).sum())
            n = int(df[rate_col].notna().sum())
            lines.append(f"\nShare of {rate_col} == {vals[-1]!r}: {tf.proportion_ci(hit, n)}")
        out = pre("\n".join(lines))
    except Exception as exc:
        out = error_box(exc)
    code = f"tf.mean_ci(df[{col!r}])\ntf.bootstrap_ci(df[{col!r}], np.median)" + (f"\nfor k, g in df.groupby({by!r}): tf.mean_ci(g[{col!r}])" if by else "")
    return layout(ws, wid, "uncertainty", "<h2>Error bars</h2>" + f + out + code_block(code))


@router.get("/{wid}/causal", response_class=HTMLResponse)
def causal(wid: str, request: Request):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    num = prof["numeric"]
    treat_expr = qp(request, "treat", "")
    outcome = qp(request, "outcome", num[0] if num else None)
    conf = qlist(request, "conf")
    level = qp(request, "level", "")
    lvl_cands = [c for c in prof["categorical"] if prof["nunique"][c] > 20]
    f = form([
        field("Treatment: a condition, as in df.eval (e.g. Country == 'Germany')", f"<input name='treat' value='{esc(treat_expr)}'>", wide=True),
        field("Outcome", select("outcome", num, outcome)),
        field("Confounders (hold Cmd/Ctrl for several)", select("conf", num + [c for c in prof["categorical"] if prof["nunique"][c] <= 50 and c not in num], conf, multiple=True)),
        field("Aggregate to one row per ... first (optional, e.g. customer)", select("level", lvl_cands, level, blank="(row level)")),
    ], "Estimate")
    hint = ("<p class='hint'>Ask: does <i>condition</i> change <i>outcome</i>, once the confounders are held fixed? For transaction logs, "
            "aggregate to one row per customer first. trustframe reports four estimators, balance, overlap, a sensitivity number "
            "and the assumptions. A placebo test re-runs it with shuffled treatment.</p>")
    if not treat_expr:
        return layout(ws, wid, "causal", "<h2>Causal effect</h2>" + hint + f)
    try:
        d = df.copy()
        d["__treated"] = d.eval(treat_expr).astype(int)
        cols = ["__treated", outcome, *conf]
        if level:
            num_conf = [c for c in conf if c in num]
            cat_conf = [c for c in conf if c not in num]
            agg = {outcome: "sum", "__treated": "max", **{c: "mean" for c in num_conf}, **{c: "first" for c in cat_conf}}
            d = d[[level, *cols]].dropna(subset=[level]).groupby(level).agg(agg).reset_index()
        res = tf.estimate_effect(d, "__treated", outcome, conf)
        plac = tf.placebo_test(d, "__treated", outcome, conf, n_permutations=200)
        text = str(res).replace("'__treated'", repr(treat_expr)) + "\n\n" + str(plac)
        out = (f"<p class='hint'>{len(d):,} units; treated: {int(d['__treated'].sum()):,}</p>" if level else "") + pre(text)
    except Exception as exc:
        out = error_box(exc)
    code = (f"df['treated'] = df.eval({treat_expr!r}).astype(int)\n"
            + (f"df = df.groupby({level!r}).agg(...)  # one row per {level}\n" if level else "")
            + f"print(tf.estimate_effect(df, 'treated', {outcome!r}, {conf!r}))\nprint(tf.placebo_test(df, 'treated', {outcome!r}, {conf!r}))")
    return layout(ws, wid, "causal", "<h2>Causal effect</h2>" + hint + f + out + code_block(code))


@router.get("/{wid}/parity", response_class=HTMLResponse)
def parity(wid: str, request: Request):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    num = prof["numeric"]
    group = qp(request, "group", sorted(prof["categorical"], key=lambda c: prof["nunique"][c])[0] if prof["categorical"] else None)
    col = qp(request, "col", _guess(num, ["id", "customer"]) if num else None)
    agg = qp(request, "agg", "mean")
    f = form([
        field("Group by", select("group", list(df.columns), group)),
        field("Column", select("col", num, col)),
        field("Aggregate", select("agg", ["mean", "sum", "count", "nunique"], agg)),
    ], "Compare backends")
    hint = ("<p class='hint'>The same aggregate written the way most people (and LLMs) would write it in each tool. The tools disagree "
            "on missing values: pandas drops rows whose group key is missing, SQL and Polars keep a NULL group; "
            "<code>count</code> means non-null values in pandas and SQL COUNT(col) but rows in Polars <code>len()</code>.</p>")
    try:
        import polars as pl

        sql_agg = {"mean": f'AVG("{col}")', "sum": f'SUM("{col}")', "count": f'COUNT("{col}")', "nunique": f'COUNT(DISTINCT "{col}")'}[agg]
        pl_expr = {"mean": pl.col(col).mean(), "sum": pl.col(col).sum(), "count": pl.len(), "nunique": pl.col(col).n_unique()}[agg]
        small = df[[group, col]].copy()
        if small[group].dtype == object:
            small[group] = small[group].astype(str).where(small[group].notna())
        impls = {
            "pandas": lambda d: d.groupby(group, as_index=False)[col].agg(agg),
            "polars": ("polars", lambda d: d.group_by(group).agg(pl_expr.alias(col))),
            "duckdb": f'SELECT "{group}", {sql_agg} AS "{col}" FROM df GROUP BY "{group}"',
        }
        res = tf.check_parity(small, impls, keys=[group])
        out = pre(str(res))
    except Exception as exc:
        out = error_box(exc) + f"<pre class='hint'>{esc(traceback.format_exc(limit=1))}</pre>"
    code = (f"tf.check_parity(df, {{\n  'pandas': lambda d: d.groupby({group!r}, as_index=False)[{col!r}].{agg}(),\n"
            f"  'polars': ('polars', lambda d: d.group_by({group!r}).agg(...)),\n  'duckdb': 'SELECT ... GROUP BY \"{group}\"',\n}}, keys=[{group!r}])")
    return layout(ws, wid, "parity", "<h2>pandas vs Polars vs SQL</h2>" + hint + f + out + code_block(code))


def _short(msg: str) -> str:
    return msg.split(";")[0]


def scan_cached(ws: dict, target=None, time_col=None):
    cache = ws.setdefault("scan_cache", {})
    key = (target, time_col)
    if key not in cache:
        cache[key] = tf.scan(ws["df"], target=target, time_col=time_col)
    return cache[key]


@router.get("/{wid}/report", response_class=HTMLResponse)
def report(wid: str, request: Request):
    ws = get_ws(wid)
    df, prof = ws["df"], ws["profile"]
    first = not ran(request)
    mode, a, b, mfields = _metric_fields(df, prof, request, first)
    pcol, gran, pcands = _period_fields(df, prof, request, first)
    agg = qp(request, "agg", default_agg(mode, a))
    audience = qp(request, "audience", "analyst")
    text = qp(request, "text", "")
    if not pcol:
        return layout(ws, wid, "report", "<h2>Report + verify</h2><div class='err'>No date or low-cardinality column to compare.</div>")
    is_date = pcol in prof["dates"]
    periods = period_series(df, pcol, gran)
    labels, d_before, d_after, note = default_periods(periods, df[pcol] if is_date else None, gran)
    before = qp(request, "before", d_before) if qp(request, "before") in labels else d_before
    after = qp(request, "after", d_after) if qp(request, "after") in labels else d_after
    dims = [c for c in sorted(prof["categorical"], key=lambda c: prof["nunique"][c]) if c != pcol][:2]
    f = form(mfields + [
        field("Aggregate (sum things that add up, average the rest)", select("agg", ["sum", "mean"], agg)),
        field("Compare periods or groups of", select("pcol", pcands, pcol)),
        field("Granularity (date columns)", select("gran", ["day", "week", "month", "quarter", "year"], gran)),
        field("Before / first group", select("before", labels, before)),
        field("After / second group", select("after", labels, after)),
        field("Audience", select("audience", ["analyst", "exec"], audience)),
        field("Paste a summary to check against these numbers (optional)", f"<textarea name='text' rows='3'>{esc(text)}</textarea>", wide=True),
    ], "Build report")
    try:
        exp, label, m = run_explain(df, mode, a, b, agg, periods, before, after, dims)
        scan_rep = scan_cached(ws)
        metric_cols = [c for c in (a, b) if c] if mode != "count" else []

        # caveats that actually touch the numbers in the headline
        caveats = []
        for issue in scan_rep.issues:
            if issue.column in metric_cols and issue.kind in ("sign", "extreme", "placeholder", "type", "unit_change"):
                caveats.append(f"{issue.column}: {_short(issue.message)}. These rows are included.")
        dup = next((i for i in scan_rep.issues if i.kind == "duplicates" and "exact duplicates" in i.message), None)
        if dup:
            caveats.append(f"{_short(dup.message)}; they are counted as uploaded.")
        if mode != "count" and m.isna().any():
            caveats.append(f"{int(m.isna().sum()):,} rows have no value for the metric and are left out.")

        r = tf.Report(f"{ws['name']}: {label}, {before} vs {after}")
        unit = "" if is_date else ""
        r.add("before", exp.before_value, source=f"{label}, {pcol} = {before}", caveat=caveats)
        r.add("after", exp.after_value, source=f"{label}, {pcol} = {after}")
        r.add("change", exp.delta, source="after - before")
        r.add("change_pct", exp.pct_change, fmt="pct")
        r.add("rows", len(df), fmt="int")
        r.add("issue_count", len(scan_rep), fmt="int", source="tf.scan")
        r.section("Headline")
        verb = "went from {before} in " + str(before) + " to {after} in " + str(after) if is_date else \
            "was {before} for " + f"{pcol} = {before}" + " and {after} for " + f"{pcol} = {after}"
        r.write(f"The {label} {verb} (a difference of {{change}}, {{change_pct}}).")
        if exp.path and exp.delta:
            top = exp.path[0]
            r.add("driver", f"{top['dimension']} = {top['segment']}")
            r.add("driver_contribution", top["contribution"])
            r.add("driver_share", top["share_of_total"], fmt="pct")
            sentence = "The largest driver was {driver}, contributing {driver_contribution} ({driver_share} of the difference)"
            if top["share_of_total"] > 1.01:
                r.add("offset", top["contribution"] - exp.delta)
                sentence += ". That is more than the whole difference because other segments moved the other way, by {offset} in total"
            r.write(sentence + ".")
        if note:
            r.write(note, detail=True)
        r.section("Data quality")
        if len(scan_rep):
            r.write("Scanning all {rows} rows found {issue_count} issue(s). Figures above use every row as uploaded; none of these were corrected.")
            shown = scan_rep.issues if audience == "analyst" else [i for i in scan_rep.issues if i.severity != "low"][:3]
            for issue in shown[:10]:
                where = issue.column if issue.column is not None else "whole table"
                r.write(f"{issue.severity.upper()} - {where}: {issue.message}")
        else:
            r.write("Scanning all {rows} rows found no data-quality issues.")
        out = r.render("html", audience=audience)
        body_start, body_end = out.index("<body>") + 6, out.index("</body>")
        out = f"<div class='card'>{out[body_start:body_end]}</div>"
        if text:
            v = r.verify(text)
            out += "<h3>Your summary, checked</h3>" + pre(str(v))
    except Exception as exc:
        out = error_box(exc)
    hint = ("<p class='hint'>Every number in the report comes from a computed fact. Caveats about the columns behind the metric "
            "(negative values, extremes, duplicates, missing values) are attached as numbered footnotes. "
            "Paste a summary (yours or an LLM's) to see which of its numbers the facts back up.</p>")
    return layout(ws, wid, "report", "<h2>Report + verify</h2>" + hint + f + out)
