"""trustframe playground: try every module on public datasets.

Run:   ./run.sh        then open http://127.0.0.1:8000
"""
from __future__ import annotations

import base64
import html
import inspect
import io
import math
import textwrap
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

import trustframe as tf
from datasets import SOURCES, load
from demos import DEMOS, LLM_SUMMARY, build_report
from workspace import WORKSPACES, router as workspace_router

app = FastAPI(
    title="trustframe playground",
    version=tf.__version__,
    description="Runs every trustframe module on public datasets. Start at / for the guided list, or use the endpoints below.",
)
app.include_router(workspace_router)


# --------------------------------------------------------------------------- helpers


def jsonable(obj):
    """Make numpy/pandas values JSON-safe (NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, (pd.Timestamp, pd.Period)):
        return str(obj)
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def source_of(fn) -> str:
    return textwrap.dedent(inspect.getsource(fn))


CSS = """
body{font-family:system-ui,-apple-system,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1f2328;line-height:1.5}
h1{margin-bottom:.2rem} h2{margin-top:2.2rem;border-bottom:1px solid #d0d7de;padding-bottom:.3rem}
.demo{border:1px solid #d0d7de;border-radius:8px;padding:.8rem 1rem;margin:.8rem 0}
.demo a{font-weight:600} .look{color:#57606a;font-size:.93rem;margin:.3rem 0}
.links a{font-weight:400;font-size:.85rem;margin-right:.8rem}
pre{background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;padding:.8rem;overflow:auto;font-size:.82rem;line-height:1.45}
.tag{display:inline-block;background:#ddf4ff;color:#0969da;border-radius:1rem;padding:0 .5rem;font-size:.75rem;margin-right:.3rem}
form{border:2px dashed #0969da;border-radius:8px;padding:1rem} input,button{font-size:.95rem;margin:.2rem 0}button{background:#1f883d;color:#fff;border:0;border-radius:6px;padding:.45rem 1rem;cursor:pointer}
"""


def page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                        f"<style>{CSS}</style></head><body>{body}</body></html>")


# --------------------------------------------------------------------------- index


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    groups: dict = {}
    for d in DEMOS.values():
        groups.setdefault(d["group"], []).append(d)
    parts = [
        "<h1>trustframe playground</h1>",
        f"<p>trustframe {tf.__version__}.</p>",
        "<h2>Test it on your own data</h2>",
        "<form action='/workspace/upload' method='post' enctype='multipart/form-data' style='display:flex;gap:1rem;align-items:center;flex-wrap:wrap'>"
        "<input type='file' name='file' accept='.csv,text/csv' required><button type='submit'>Open in workspace</button></form>"
        "<p class='look'>Upload a CSV and you get a workspace with every tool: quality scan, audited cleaning, "
        "why-did-it-change, error bars, causal effect, pandas vs Polars vs SQL, and a verified report. "
        "Your file stays in this server's memory only.</p>"
        + ("<p class='look'>Recent uploads: " + ", ".join(f"<a href='/workspace/{k}/overview'>{html.escape(v['name'])}</a>" for k, v in reversed(list(WORKSPACES.items()))) + "</p>" if WORKSPACES else ""),
        "<h2 style='margin-top:2.5rem'>Or explore the guided demos on public datasets</h2>",
        "<p>Each demo says what to look for, shows the exact code and its output. <code>?format=json</code> gives raw JSON; "
        "the API docs are at <a href='/docs'>/docs</a>.</p>",
    ]
    for group, items in groups.items():
        parts.append(f"<h2>{html.escape(group)}</h2>")
        for d in items:
            tags = "".join(f"<span class='tag'>{html.escape(x)}</span>" for x in d["datasets"])
            parts.append(
                f"<div class='demo'><a href='/demo/{d['slug']}/view'>{html.escape(d['title'])}</a> {tags}"
                f"<div class='look'>{html.escape(d['look_for'])}</div>"
                f"<div class='links'><a href='/demo/{d['slug']}/view'>view</a><a href='/demo/{d['slug']}?format=text'>text</a>"
                f"<a href='/demo/{d['slug']}'>json</a></div></div>"
            )
    parts += [
        "<h2>Reports (gap #10)</h2>",
        "<div class='demo'><a href='/report?audience=analyst'>Report built from real results (analyst version)</a>"
        "<div class='look'>Every number is filled in from computed facts; the caveat on the diff-in-diff result is attached as a footnote. "
        "Compare with the <a href='/report?audience=exec'>executive version</a>, which drops detail paragraphs and the facts table.</div></div>",
        "<div class='demo'><a href='/report/verify/view'>Check an LLM-written summary against the report's facts</a>"
        "<div class='look'>Each number in the summary is marked supported or unsupported. POST your own text to /report/verify.</div></div>",
        "<div class='demo'><a href='/report/chart-lint'>Lint a misleading chart vs a fair one (Gapminder)</a>"
        "<div class='look'>The left chart truncates the y-axis and squeezes 9 slices into a pie; the right one should come back clean.</div></div>",
        "<h2>Sample size calculator</h2>",
        "<div class='demo'><a href='/uncertainty/sample-size?baseline=0.1&mde=0.02'>/uncertainty/sample-size?baseline=0.1&amp;mde=0.02</a>"
        "<div class='look'>Users per arm needed to detect a 10% to 12% conversion lift; change the numbers in the URL.</div></div>",
        "<h2>Datasets</h2><ul>"
        + "".join(f"<li><a href='/datasets/{k}'>{k}</a>: {html.escape(v['about'])} "
                  f"<a href='{html.escape(v['url'])}'>source</a></li>" for k, v in SOURCES.items())
        + "<li>sklearn breast_cancer and diabetes: bundled with scikit-learn.</li></ul>",
    ]
    return page("trustframe playground", "".join(parts))


# --------------------------------------------------------------------------- datasets


@app.get("/datasets", summary="List the public datasets")
def list_datasets():
    return {k: {"about": v["about"], "url": v["url"]} for k, v in SOURCES.items()}


@app.get("/datasets/{name}", summary="Preview a dataset")
def preview_dataset(name: str, rows: int = Query(10, ge=1, le=500)):
    if name not in SOURCES:
        raise HTTPException(404, f"unknown dataset; choose from {list(SOURCES)}")
    df = load(name)
    return jsonable({"name": name, "shape": list(df.shape), "dtypes": {c: str(t) for c, t in df.dtypes.items()},
                     "missing": df.isna().sum().to_dict(), "head": df.head(rows)})


# --------------------------------------------------------------------------- demos


def _run(slug: str, seed: Optional[int]):
    if slug not in DEMOS:
        raise HTTPException(404, f"unknown demo; choose from {list(DEMOS)}")
    d = DEMOS[slug]
    fn = d["fn"]
    kwargs = {"seed": seed} if seed is not None and "seed" in inspect.signature(fn).parameters else {}
    summary, details = fn(**kwargs)
    return d, summary, details


@app.get("/demo", summary="List demos")
def list_demos():
    return [{k: v for k, v in d.items() if k != "fn"} for d in DEMOS.values()]


@app.get("/demo/{slug}", summary="Run a demo (JSON, or ?format=text)")
def run_demo(slug: str, format: str = Query("json", pattern="^(json|text)$"), seed: Optional[int] = None):
    d, summary, details = _run(slug, seed)
    if format == "text":
        return PlainTextResponse(
            f"{d['title']}\n{'=' * len(d['title'])}\n\nWHAT TO LOOK FOR\n{textwrap.fill(d['look_for'], 100)}\n\n"
            f"CODE\n{source_of(d['fn'])}\nOUTPUT\n{summary}\n"
        )
    return jsonable({"demo": slug, "title": d["title"], "datasets": d["datasets"], "look_for": d["look_for"],
                     "code": source_of(d["fn"]), "summary": summary, "details": details})


@app.get("/demo/{slug}/view", response_class=HTMLResponse, include_in_schema=False)
def view_demo(slug: str, seed: Optional[int] = None):
    d, summary, _ = _run(slug, seed)
    seed_note = ""
    if "seed" in inspect.signature(d["fn"]).parameters:
        nxt = (seed or 0) + 1
        seed_note = f"<p>Random: <a href='/demo/{slug}/view?seed={nxt}'>run again with seed {nxt}</a></p>"
    body = (
        f"<p><a href='/'>&larr; all demos</a></p><h1>{html.escape(d['title'])}</h1>"
        f"<h2>What to look for</h2><p>{html.escape(d['look_for'])}</p>"
        f"<h2>Output</h2><pre>{html.escape(summary)}</pre>{seed_note}"
        f"<h2>Code that ran</h2><pre>{html.escape(source_of(d['fn']))}</pre>"
        f"<p class='links'><a href='/demo/{slug}?format=text'>plain text</a> <a href='/demo/{slug}'>JSON</a></p>"
    )
    return page(d["title"], body)


# --------------------------------------------------------------------------- upload your own data


@app.post("/scan/upload", summary="Scan your own CSV")
async def scan_upload(file: UploadFile = File(...), target: Optional[str] = Form(None), time_col: Optional[str] = Form(None),
                      format: str = Form("html")):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"could not read CSV: {exc}")
    target = target or None
    time_col = time_col or None
    if time_col and time_col in df.columns:
        parsed = pd.to_datetime(df[time_col], errors="coerce")
        if parsed.notna().mean() > 0.9:
            df[time_col] = parsed
    try:
        report = tf.scan(df, target=target, time_col=time_col)
    except KeyError as exc:
        raise HTTPException(400, f"{exc}; columns are {list(df.columns)}")
    if format == "json":
        return jsonable({"file": file.filename, "shape": list(df.shape), "issues": report.to_frame()})
    return page("scan result", f"<p><a href='/'>&larr; back</a></p><h1>{html.escape(file.filename or 'upload')}</h1>"
                               f"<pre>{html.escape(str(report))}</pre>")


# --------------------------------------------------------------------------- reports


@app.get("/report", response_class=HTMLResponse, summary="HTML report built from real results")
def report(audience: str = Query("analyst", pattern="^(analyst|exec)$")):
    return HTMLResponse(build_report().render("html", audience=audience))


@app.get("/report/markdown", response_class=PlainTextResponse, summary="Same report as Markdown")
def report_md(audience: str = Query("analyst", pattern="^(analyst|exec)$")):
    return build_report().render("markdown", audience=audience)


class VerifyIn(BaseModel):
    text: str = LLM_SUMMARY


@app.post("/report/verify", summary="Check numbers in your text against the report's facts")
def verify(body: VerifyIn):
    r = build_report()
    res = r.verify(body.text)
    return jsonable({"ok": res.ok, "summary": str(res), "claims": res.claims,
                     "facts": {k: f.formatted(with_ci=True) for k, f in r.facts.items()}})


@app.get("/report/verify/view", response_class=HTMLResponse, include_in_schema=False)
def verify_view(text: str = LLM_SUMMARY):
    r = build_report()
    res = r.verify(text)
    facts = "\n".join(f"{k:<18} {f.formatted(with_ci=True)}" for k, f in r.facts.items())
    body = (
        "<p><a href='/'>&larr; all demos</a></p><h1>Verify a summary against computed facts</h1>"
        "<h2>What to look for</h2><p>This sample summary reads like something an LLM might write. The revenue figures and the 2.2-point drop check out; the '9% relative drop' has no supporting fact (the computed relative change is about 8%). Note what is <em>not</em> checked: 'led by USA' is wrong (Germany led among countries) but it is a claim, not a number. Edit the text and submit to try your own.</p>"
        f"<form method='get'><textarea name='text' rows='4' style='width:100%'>{html.escape(text)}</textarea>"
        "<br><button type='submit'>Verify</button></form>"
        f"<h2>Result</h2><pre>{html.escape(str(res))}</pre><h2>Facts available</h2><pre>{html.escape(facts)}</pre>"
        f"<h2>Code that ran</h2><pre>{html.escape(source_of(build_report))}\nresult = build_report().verify(text)</pre>"
    )
    return page("verify", body)


@app.get("/report/chart-lint", response_class=HTMLResponse, summary="Lint a misleading chart vs a fair one")
def chart_lint():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = load("gapminder")
    latest = g[g["year"] == 2005]
    by_region = latest.groupby("region")["life_expect"].mean().sort_values()
    top9 = latest.nlargest(9, "pop")

    bad, (b1, b2) = plt.subplots(1, 2, figsize=(10, 4))
    b1.bar(by_region.index, by_region.values)
    b1.set_ylim(by_region.min() - 2, by_region.max() + 1)
    b1.tick_params(axis="x", rotation=45, labelsize=7)
    b2.pie(top9["pop"], labels=top9["country"], textprops={"fontsize": 6})
    bad.tight_layout()

    good, (g1, g2) = plt.subplots(1, 2, figsize=(10, 4))
    g1.barh(by_region.index, by_region.values)
    g1.set_xlabel("Mean life expectancy, 2005 (years)")
    g1.set_title("Life expectancy by region")
    t = top9.sort_values("pop")
    g2.barh(t["country"], t["pop"] / 1e6)
    g2.set_xlabel("Population, 2005 (millions)")
    g2.set_title("Most populous countries")
    good.tight_layout()

    def png(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()

    bad_issues, good_issues = tf.lint_chart(bad), tf.lint_chart(good)
    body = (
        "<p><a href='/'>&larr; all demos</a></p><h1>Chart lint on Gapminder</h1>"
        f"<h2>Misleading version</h2><img src='data:image/png;base64,{png(bad)}' style='max-width:100%'>"
        f"<pre>{html.escape(chr(10).join(bad_issues) or 'no issues')}</pre>"
        f"<h2>Fair version</h2><img src='data:image/png;base64,{png(good)}' style='max-width:100%'>"
        f"<pre>{html.escape(chr(10).join(good_issues) or 'no issues')}</pre>"
        f"<h2>Code that ran</h2><pre>{html.escape(source_of(chart_lint))}</pre>"
    )
    return page("chart lint", body)


# --------------------------------------------------------------------------- calculators


@app.get("/uncertainty/sample-size", summary="Sample size for an A/B test or a survey")
def sample_size(baseline: float = Query(0.1, gt=0, lt=1), mde: float = Query(0.02, gt=0, lt=1),
                margin: float = Query(0.03, gt=0, lt=1)):
    try:
        per_arm = tf.sample_size_ab(baseline, mde)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {
        "ab_test": f"To detect {baseline:.1%} -> {baseline + mde:.1%} (alpha 0.05, power 80%) you need {per_arm:,} per arm.",
        "per_arm": per_arm,
        "mde_with_1000_per_arm": f"With 1,000 per arm you can detect a lift of about {tf.minimum_detectable_effect(1000, baseline):.2%} (absolute).",
        "survey": f"To estimate a proportion within +/-{margin:.0%} you need {tf.sample_size_proportion(margin):,} responses.",
    }
