"""Reports whose numbers are computed, not typed, with caveats that cannot be dropped.

* :class:`Report` - register facts (values, intervals, caveats, sources), write
  prose with ``{placeholders}``, render Markdown or HTML for an executive or an
  analyst. A number can only appear in the prose if it is a registered fact.
* :func:`verify_text` - check every number in free text (an LLM summary, an
  email draft) against the facts and list the ones nothing supports.
* :func:`lint_chart` - flag misleading or hard-to-read matplotlib charts.
"""
from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Union

from ._util import fmt_num, fmt_pct

__all__ = ["Report", "Fact", "verify_text", "VerificationResult", "lint_chart", "UnknownFactError"]


def _compact(nums: list) -> str:
    """[1, 2, 3, 5] -> '1-3, 5'"""
    nums = sorted(set(nums))
    parts, start = [], nums[0]
    for prev, cur in zip(nums, nums[1:] + [None]):
        if cur != prev + 1:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = cur
    return ", ".join(parts)


class UnknownFactError(KeyError):
    """A placeholder in the report text names a fact that was never added."""


@dataclass
class Fact:
    name: str
    value: Any
    ci: Optional[tuple] = None
    fmt: Optional[str] = None
    unit: str = ""
    caveats: list = field(default_factory=list)
    source: Optional[str] = None
    confidence: float = 0.95

    def _f(self, v) -> str:
        if self.fmt is None:
            s = fmt_num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
        elif self.fmt == "pct":
            s = fmt_pct(v)
        elif self.fmt == "pp":
            s = f"{float(v) * 100:.1f} pp"
        elif self.fmt == "money":
            s = ("-" if float(v) < 0 else "") + "$" + fmt_num(abs(float(v)))
        elif self.fmt == "int":
            s = f"{round(float(v)):,}"
        else:
            s = format(v, self.fmt)
        return f"{s}{(' ' + self.unit) if self.unit else ''}"

    def formatted(self, with_ci: bool = False) -> str:
        s = self._f(self.value)
        if with_ci and self.ci is not None:
            s += f" ({self.confidence:.0%} CI {self._f(self.ci[0])} to {self._f(self.ci[1])})"
        return s

    def numbers(self) -> list[float]:
        out = []
        for v in (self.value, *(self.ci or ())):
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                out.append(f)
        return out


_PH = re.compile(r"\{([A-Za-z_][\w]*)(\|ci)?\}")


class Report:
    """A report built from registered facts.

    >>> r = tf.Report("Q3 revenue review")
    >>> r.add("revenue", 1.23e6, fmt="money", source="finance.revenue_q3")
    >>> r.add("growth", -0.12, fmt="pct", ci=(-0.15, -0.09), caveat="Q3 excludes refunds still pending")
    >>> r.write("Revenue was {revenue}, down {growth|ci} on Q2.")
    >>> print(r.render())
    """

    def __init__(self, title: str, *, audience: str = "analyst"):
        self.title = title
        self.audience = audience
        self.facts: dict[str, Fact] = {}
        self._blocks: list[tuple[str, str, bool]] = []  # (kind, text, detail)

    def add(
        self,
        name: str,
        value: Any,
        *,
        ci: Optional[tuple] = None,
        fmt: Optional[str] = None,
        unit: str = "",
        caveat: Union[str, Iterable[str], None] = None,
        source: Optional[str] = None,
    ) -> Fact:
        """Register a number. ``value`` may be an :class:`~trustframe.Interval` (its CI is used)."""
        confidence = 0.95
        if hasattr(value, "estimate") and hasattr(value, "low") and hasattr(value, "high"):
            ci = ci or (value.low, value.high)
            confidence = getattr(value, "confidence", 0.95)
            source = source or getattr(value, "method", None) or None
            value = value.estimate
        caveats = [caveat] if isinstance(caveat, str) else list(caveat or [])
        f = Fact(name, value, tuple(ci) if ci is not None else None, fmt, unit, caveats, source, confidence)
        self.facts[name] = f
        return f

    def section(self, heading: str, *, detail: bool = False) -> "Report":
        self._blocks.append(("h", heading, detail))
        return self

    def write(self, text: str, *, detail: bool = False) -> "Report":
        """Add a paragraph. ``{name}`` inserts a fact, ``{name|ci}`` inserts it with its interval.
        ``detail=True`` paragraphs are left out of the executive version."""
        self._blocks.append(("p", text, detail))
        return self

    def _check(self) -> None:
        unknown = sorted({m.group(1) for _, t, _ in self._blocks for m in _PH.finditer(t)} - set(self.facts))
        if unknown:
            raise UnknownFactError(f"text refers to facts that were never added: {unknown}")

    def render(self, format: str = "markdown", *, audience: Optional[str] = None) -> str:
        """Render as ``"markdown"`` or ``"html"`` for ``audience="exec"`` or ``"analyst"``."""
        self._check()
        audience = audience or self.audience
        if format not in ("markdown", "html"):
            raise ValueError("format must be 'markdown' or 'html'")
        md = format == "markdown"
        notes: list[str] = []

        def mark(fact: Fact) -> str:
            nums = []
            for c in fact.caveats:
                if c not in notes:
                    notes.append(c)
                nums.append(notes.index(c) + 1)
            if not nums:
                return ""
            if md:
                return "".join(f"[^{n}]" for n in nums)
            return f"<sup>[{_compact(nums)}]</sup>"

        def fill(text: str) -> str:
            parts, pos = [], 0
            for m in _PH.finditer(text):
                lit = text[pos : m.start()]
                parts.append(lit if md else html.escape(lit))
                f = self.facts[m.group(1)]
                val = f.formatted(with_ci=bool(m.group(2)))
                parts.append((val if md else html.escape(val)) + mark(f))
                pos = m.end()
            tail = text[pos:]
            parts.append(tail if md else html.escape(tail))
            return "".join(parts)

        body: list[str] = []
        for kind, text, detail in self._blocks:
            if detail and audience == "exec":
                continue
            if kind == "h":
                body.append(f"## {text}" if md else f"<h2>{html.escape(text)}</h2>")
            else:
                body.append(fill(text) if md else f"<p>{fill(text)}</p>")

        if audience != "exec" and self.facts:
            if md:
                rows = ["| Fact | Value | Interval | Source |", "|---|---|---|---|"]
                for f in self.facts.values():
                    ci = f"{f._f(f.ci[0])} to {f._f(f.ci[1])}" if f.ci else ""
                    rows.append(f"| {f.name} | {f.formatted()} | {ci} | {f.source or ''} |")
                body += ["## Facts", "\n".join(rows)]
            else:
                trs = "".join(
                    f"<tr><td>{html.escape(f.name)}</td><td>{html.escape(f.formatted())}</td>"
                    f"<td>{html.escape(f'{f._f(f.ci[0])} to {f._f(f.ci[1])}' if f.ci else '')}</td>"
                    f"<td>{html.escape(f.source or '')}</td></tr>"
                    for f in self.facts.values()
                )
                body.append(
                    "<h2>Facts</h2><table><thead><tr><th>Fact</th><th>Value</th><th>Interval</th><th>Source</th></tr></thead>"
                    f"<tbody>{trs}</tbody></table>"
                )
        if notes:
            if md:
                body.append("## Caveats\n\n" + "\n".join(f"[^{i}]: {c}" for i, c in enumerate(notes, 1)))
            else:
                body.append("<h2>Caveats</h2><ol>" + "".join(f"<li>{html.escape(c)}</li>" for c in notes) + "</ol>")

        if md:
            return f"# {self.title}\n\n" + "\n\n".join(body) + "\n"
        return (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{html.escape(self.title)}</title><style>"
            "body{font-family:system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#1f2328}"
            "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #d0d7de;padding:.35rem .5rem;text-align:left}"
            "sup{color:#9a6700}h2{margin-top:2rem}</style></head><body>"
            f"<h1>{html.escape(self.title)}</h1>" + "".join(body) + "</body></html>"
        )

    def save(self, path: str, *, audience: Optional[str] = None) -> str:
        fmt = "html" if str(path).lower().endswith((".html", ".htm")) else "markdown"
        text = self.render(fmt, audience=audience)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return str(path)

    def verify(self, text: str, **kwargs) -> "VerificationResult":
        """Check numbers in external text (e.g. an LLM-written summary) against this report's facts."""
        return verify_text(text, self.facts, **kwargs)


# --------------------------------------------------------------------------- verification

_NUM = re.compile(
    r"(?<![\w.])(?P<neg>[-−])?(?P<cur>[$€£])?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<suf>%|percent\b|percentage points?\b|points?\b|pp\b|k\b|K\b|thousand\b|M\b|mn\b|million\b|B\b|bn\b|billion\b))?"
)
_MULT = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "mn": 1e6, "million": 1e6, "B": 1e9, "bn": 1e9, "billion": 1e9}


@dataclass
class VerificationResult:
    claims: list

    @property
    def unsupported(self) -> list:
        return [c for c in self.claims if not c["supported"]]

    @property
    def supported(self) -> list:
        return [c for c in self.claims if c["supported"]]

    @property
    def ok(self) -> bool:
        return not self.unsupported

    def summary(self) -> str:
        head = f"{len(self.claims)} number(s) checked: {len(self.supported)} supported, {len(self.unsupported)} unsupported"
        lines = [head]
        for c in self.claims:
            mark = "ok" if c["supported"] else "!!"
            if c["fact"]:
                detail = (c.get("fact_display") or fmt_num(c["fact_value"])) + (f": {c['fact_source']}" if c.get("fact_source") else "")
                src = f" = {c['fact']} ({detail})"
            else:
                src = " (no matching fact)"
            lines.append(f"  {mark} {c['text']!r}{src}   ...{c['context']}...")
        return "\n".join(lines)

    __str__ = summary


def verify_text(
    text: str,
    facts: Union[dict, Iterable[Fact], "Report"],
    *,
    rtol: float = 0.005,
    ignore_years: bool = True,
    ignore: Iterable[float] = (),
) -> VerificationResult:
    """List every number in ``text`` and whether a fact supports it.

    ``facts`` is a :class:`Report`, a list of :class:`Fact`, or a plain
    ``{name: value}`` dict. A number matches a fact if it equals the value or an
    interval bound after allowing for the rounding shown in the text (``"1.2M"``
    matches 1,234,567) and for percentages written for fractions
    (``"12%"`` matches 0.12). Integers that look like years are skipped.
    """
    if isinstance(facts, Report):
        facts = facts.facts
    if isinstance(facts, dict):
        flist = [v if isinstance(v, Fact) else Fact(k, getattr(v, "estimate", v), ci=(v.low, v.high) if hasattr(v, "low") else None) for k, v in facts.items()]
    else:
        flist = list(facts)
    ignore = set(float(x) for x in ignore)
    claims = []
    for m in _NUM.finditer(text):
        raw = m.group("num")
        val = float(raw.replace(",", ""))
        if m.group("neg"):
            val = -val
        suf = m.group("suf")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        mult = _MULT.get(suf, 1.0) if suf else 1.0
        if ignore_years and not suf and not m.group("cur") and "." not in raw and "," not in raw and 1900 <= abs(val) <= 2100:
            continue
        if abs(val) in ignore:
            continue
        shown = val * mult
        tol_round = 0.5 * 10 ** (-decimals) * mult
        candidates = [shown]
        if suf in ("%", "percent", "pp") or (suf or "").startswith(("point", "percentage")):
            candidates = [val / 100, val]  # 12% may be stored as 0.12 or 12
            tol_round_list = [tol_round / 100, tol_round]
        else:
            tol_round_list = [tol_round]
        match = None
        matched = (None, None, None)
        for f in flist:
            for fv in f.numbers():
                for cand, tr in zip(candidates, tol_round_list):
                    for sign in (1, -1):  # "fell 12%" may be stored as -0.12
                        if abs(sign * cand - fv) <= max(tr, rtol * abs(fv)) + 1e-12:
                            match = f.name
                            matched = (fv, f.source, f._f(fv))
                            break
                    if match:
                        break
                if match:
                    break
            if match:
                break
        start, end = max(0, m.start() - 30), min(len(text), m.end() + 30)
        claims.append(
            {
                "text": m.group(0).strip(),
                "value": shown,
                "supported": match is not None,
                "fact": match,
                "fact_value": matched[0],
                "fact_source": matched[1],
                "fact_display": matched[2],
                "context": text[start:end].replace("\n", " "),
            }
        )
    return VerificationResult(claims)


# --------------------------------------------------------------------------- chart lint


def lint_chart(obj: Any) -> list[str]:
    """Flag common chart problems in a matplotlib Figure or Axes.

    Checks: bar axes not starting at zero, pie charts with many slices, too many
    lines, missing axis labels, several series without a legend, dual y-axes.
    """
    try:
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle, Wedge
    except ImportError as exc:  # pragma: no cover
        raise ImportError("lint_chart needs matplotlib: pip install 'trustframe[plot]'") from exc
    if isinstance(obj, Figure):
        axes = obj.get_axes()
    elif isinstance(obj, Axes):
        axes = [obj]
    else:
        axes = list(obj)
    issues = []
    positions = {}
    for i, ax in enumerate(axes):
        name = ax.get_title() or f"axes {i + 1}"
        bars = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_width() != 0 and p.get_height() != 0]
        wedges = [p for p in ax.patches if isinstance(p, Wedge)]
        lines = [ln for ln in ax.get_lines() if ln.get_visible() and len(ln.get_xdata()) > 1]
        if len(bars) >= 2:
            ys = {round(p.get_y(), 9) for p in bars}
            xs = {round(p.get_x(), 9) for p in bars}
            if len(ys) == 1:
                lo = ax.get_ylim()[0]
                if lo > 0 and all(p.get_y() + p.get_height() > 0 for p in bars):
                    issues.append(f"{name}: bar chart's y-axis starts at {lo:g}, not 0, which exaggerates differences")
            elif len(xs) == 1:
                lo = ax.get_xlim()[0]
                if lo > 0 and all(p.get_x() + p.get_width() > 0 for p in bars):
                    issues.append(f"{name}: bar chart's x-axis starts at {lo:g}, not 0, which exaggerates differences")
        if len(wedges) > 6:
            issues.append(f"{name}: pie chart with {len(wedges)} slices is hard to read; use a sorted bar chart")
        if len(lines) > 7:
            issues.append(f"{name}: {len(lines)} lines on one axes; use small multiples or highlight the key series")
        labelled = [ln for ln in lines if not str(ln.get_label()).startswith("_")]
        if len(lines) > 1 and ax.get_legend() is None and len(labelled) < len(lines):
            issues.append(f"{name}: {len(lines)} series but no legend or labels to tell them apart")
        if (bars or lines or ax.collections) and not wedges and not ax.get_xlabel() and not ax.get_ylabel():
            issues.append(f"{name}: no axis labels; say what is measured and in which unit")
        pos = tuple(round(v, 4) for v in ax.get_position().bounds)
        if pos in positions and ax.get_visible():
            issues.append(f"{name}: shares its position with {positions[pos]} (dual y-axes); readers compare scales that are arbitrary")
        positions.setdefault(pos, name)
    return issues
