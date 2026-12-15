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
_DOWN = re.compile(
    r"\b(fell|fall|falls|falling|drop|drops|dropped|dropping|declin\w*|decreas\w*|down|lower|loss|lost|lose|shr[ai]nk\w*|"
    r"cut|cuts|reduc\w*|slid|slide|slump\w*|plung\w*|worse|bad|negative|contract\w*|dip|dips|dipped)\b", re.I)
_UP = re.compile(
    r"\b(grew|grow|grows|growing|rose|rise|rises|rising|up|increas\w*|gain\w*|higher|jump\w*|climb\w*|improv\w*|"
    r"surg\w*|soar\w*|expand\w*|positive|added|boost\w*)\b", re.I)
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")
_CLAUSE_SPLIT = re.compile(r"[,;:()\[\]]|\s(?:and|but|while|whereas)\s", re.I)
_GENERIC_NAME_WORDS = {"rate", "total", "value", "count", "number", "pct", "percent", "share", "avg", "mean", "the", "and", "of"}
# Two-letter words in fact names are kept ("eu", "us", "uk") unless they are glue words.
_SHORT_STOP = {"of", "in", "to", "is", "by", "on", "at", "as", "or", "an", "vs", "no", "up", "it", "be", "per", "a"}
# Fact names that hold a change rather than a level ("revenue_growth", "churn_delta").
_CHANGE_WORDS = {"growth", "change", "chg", "delta", "diff", "pct", "yoy", "mom", "qoq", "wow", "lift", "uplift"}
_MULT = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "mn": 1e6, "million": 1e6, "B": 1e9, "bn": 1e9, "billion": 1e9}

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
# Dates and times are labels, not claims: the day in "2024-11-15" is not a quantity to support with a fact.
_DATE_SPANS = re.compile(
    r"(?<![\d.])("
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?!\d)"  # 2024-11-15[T10:30]
    r"|\d{4}-\d{2}(?![-\d])"  # 2024-11
    r"|\d{4}/\d{1,2}/\d{1,2}"  # 2024/11/15
    r"|\d{1,2}[./]\d{1,2}[./]\d{2,4}"  # 15/11/2024, 11.15.2024
    r"|\d{1,2}(?::\d{2}){1,2}(?: ?[ap]\.?m\.?)?"  # 10:30, 10:30:15
    r"|\d{1,2}(?:[-\u2013]\d{1,2})? " + _MONTH + r"\.? \d{4}"  # 15 November 2024, 3-4 Nov 2024
    r"|" + _MONTH + r"\.? \d{1,2}(?:,? \d{4})?"  # November 15, 2024
    r")",
    re.I,
)


def _date_spans(text: str) -> list:
    return [(m.start(), m.end()) for m in _DATE_SPANS.finditer(text)]


def _inside(start: int, end: int, spans: list) -> bool:
    """True when ``text[start:end]`` lies inside one of the (sorted) spans."""
    for s, e in spans:
        if s > start:
            break
        if end <= e:
            return True
    return False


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
    def approximate(self) -> list:
        """Supported only at the low precision the text shows ("$1M" for 1.23M): not wrong, but rounded hard."""
        return [c for c in self.claims if c.get("approximate")]

    @property
    def ok(self) -> bool:
        return not self.unsupported

    def summary(self) -> str:
        n_apx = len(self.approximate)
        head = (
            f"{len(self.claims)} number(s) checked: {len(self.supported)} supported"
            + (f" ({n_apx} only approximately)" if n_apx else "")
            + f", {len(self.unsupported)} unsupported"
        )
        lines = [head]
        for c in self.claims:
            mark = "~~" if c.get("approximate") else "ok" if c["supported"] else "!!"
            if c["fact"]:
                detail = (c.get("fact_display") or fmt_num(c["fact_value"])) + (f": {c['fact_source']}" if c.get("fact_source") else "")
                src = f" = {c['fact']} ({detail})"
            else:
                src = " (no matching fact)"
            note = f" [{c['note']}]" if c.get("note") else ""
            lines.append(f"  {mark} {c['text']!r}{src}{note}   ...{c['context']}...")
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
    (``"12%"`` matches 0.12). Integers that look like years are skipped, and so are the
    parts of dates and times (``2024-11-15``, ``15/11/2024``, ``10:30``).

    Three rules keep a number from matching the wrong fact:

    * **Direction.** "fell", "dropped", "down" and similar words before the number
      (in the same sentence) let it match a negative value; "grew", "rose", "up"
      require a positive one; with neither, the sign must match exactly. "grew 12%"
      no longer passes against a stored -0.12.
    * **Context.** When the clause around a number names a fact ("churn hit 12%"),
      only facts named there can support it, so it cannot borrow another metric's 12%.
      Clauses that name no fact may match any fact.
      When several facts are named, only the best match counts: the one with the most of
      its own words in the clause. A word that every fact shares ("survival" in
      ``male_survival`` and ``female_survival``) names none of them, so "Male survival
      was 74%" is checked against ``male_survival`` only.
    * **Change facts.** With a direction word, a fact whose name holds a change (growth,
      change, delta, pct, yoy ...) is added to the facts the clause names, never put in
      their place: "Revenue grew 12% to $1.23M" matches 12% with ``growth`` or
      ``revenue_growth`` and $1.23M with ``revenue``. An unqualified ``growth`` attaches only
      when the clause names no metric or names the only level metric among the facts, so
      "Churn fell to 5%" is not read as growth when revenue is also a fact. A change fact is
      tried first only for a number written as a percentage or points. Its sign is the
      direction, so "fell 12%" does not match a growth of +0.12.
    * **Precision.** A match that holds only because the text shows one significant
      figure ("$1M" for 1.23M) is reported as *approximate*: still supported, but
      listed separately in the summary and in :attr:`VerificationResult.approximate`.

    Only numbers that appear in the facts can be supported. Derived numbers, such as
    "4 times as likely" (a ratio of two facts) or "fell 55 points" (a difference), show
    as unsupported unless you add them as facts too.
    """
    if isinstance(facts, Report):
        facts = facts.facts
    if isinstance(facts, dict):
        flist = [v if isinstance(v, Fact) else Fact(k, getattr(v, "estimate", v), ci=(v.low, v.high) if hasattr(v, "low") else None) for k, v in facts.items()]
    else:
        flist = list(facts)
    ignore = set(float(x) for x in ignore)
    dates = _date_spans(text)
    name_words = {f.name: _fact_words(f.name) for f in flist}
    full_words = dict(name_words)
    change_fact = {f.name: _is_change_name(f.name) for f in flist}
    if len(flist) >= 2:  # a word in every fact's name tells them apart from nothing
        shared = set.intersection(*(set(w) for w in name_words.values()))
        name_words = {k: [w for w in v if w not in shared] for k, v in name_words.items()}
    claims = []
    for m in _NUM.finditer(text):
        if _inside(m.start(), m.end(), dates):
            continue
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
        sentence, clause, pos = _sentence_and_clause(text, m.start(), m.end())
        direction = None if m.group("neg") else _direction(sentence, pos)
        # A shown minus sign is exact. "fell 12%" may be stored as -0.12 or as a positive size of the drop;
        # "grew 12%" must be positive; with no direction word the sign must match as written.
        signs = (1,) if m.group("neg") or direction != "down" else (1, -1)
        as_change = suf in ("%", "percent", "pp") or (suf or "").startswith(("point", "percentage"))
        named = _candidates(clause, flist, name_words, full_words, change_fact, direction is not None, as_change)
        pool = named or flist
        match = None
        matched = (None, None, None)
        approx = False
        sig = _sig_digits(raw)
        for f in pool:
            for fv in f.numbers():
                for cand, tr in zip(candidates, tol_round_list):
                    for sign in signs:
                        if direction == "up" and fv < 0:
                            continue
                        if direction == "down" and fv > 0 and change_fact[f.name]:
                            continue  # a positive change means it went up
                        err = abs(sign * cand - fv)
                        if err <= max(tr, rtol * abs(fv)) + 1e-12:
                            match = f.name
                            matched = (fv, f.source, f._f(fv))
                            approx = sig <= 1 and err > rtol * abs(fv) + 1e-12
                            break
                    if match:
                        break
                if match:
                    break
            if match:
                break
        note = ""
        if match is None:
            others = [f for f in flist if f not in pool] if named else []
            if any(_matches_any(f, candidates, tol_round_list, (1, -1), rtol) for f in others):
                note = f"the clause names {', '.join(f.name for f in named)}, but the number belongs to another fact"
            elif any(_matches_any(f, candidates, tol_round_list, (1, -1), rtol) for f in pool):
                note = ("the text says it went up, but the fact is negative" if direction == "up"
                        else "the sign does not match")
        elif approx:
            note = f"only at the one significant figure shown; the fact is {matched[2] or fmt_num(matched[0])}"
        start, end = max(0, m.start() - 30), min(len(text), m.end() + 30)
        claims.append(
            {
                "text": m.group(0).strip(),
                "value": shown,
                "supported": match is not None,
                "approximate": bool(match is not None and approx),
                "note": note,
                "fact": match,
                "fact_value": matched[0],
                "fact_source": matched[1],
                "fact_display": matched[2],
                "context": text[start:end].replace("\n", " "),
            }
        )
    return VerificationResult(claims)


def _fact_words(name: str) -> list:
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name)).lower()
    out = []
    for w in re.split(r"[^a-z0-9]+", words):
        if (len(w) >= 3 or (len(w) == 2 and w.isalpha() and w not in _SHORT_STOP)) and w not in _GENERIC_NAME_WORDS:
            out.append(w[:-1] if len(w) > 4 and w.endswith("s") else w)
    return out


def _is_change_name(name: str) -> bool:
    words = re.split(r"[^a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name)).lower())
    return any(w in _CHANGE_WORDS for w in words)


def _best_named(clause: str, flist: list, name_words: dict) -> list:
    """The facts the clause names best: most of their own words present."""
    scores = {}
    for f in flist:
        hits = sum(1 for w in name_words[f.name] if _names_fact(clause, [w]))
        if hits:
            scores[f.name] = hits
    if not scores:
        return []
    top = max(scores.values())
    return [f for f in flist if scores.get(f.name) == top]


def _candidates(clause, flist, name_words, full_words, change_fact, has_direction, as_change) -> list:
    """The facts a number in this clause may match, in the order to try them.

    The facts the clause names best always stay in. With a direction word ("grew", "fell"),
    change facts are added alongside them, never in their place, so "Revenue grew 12% to $1.23M"
    can match growth with 12% and revenue with $1.23M:

    * a qualified change fact (``revenue_growth``) when the clause names its metric;
    * an unqualified one (``growth``) when the clause names the only level metric among the
      facts, so it cannot attach to churn when revenue is also a fact.

    A clause that names no fact keeps every fact as a candidate.

    Change facts are tried first only for a number written as a percentage or points.
    """
    named = _best_named(clause, flist, name_words)
    if not has_direction:
        return named
    if not named:
        # The clause names nothing ("... to $1.23M"): every fact stays a candidate, as without a
        # direction word; only the order changes.
        if not as_change:
            return []
        return [f for f in flist if change_fact[f.name]] + [f for f in flist if not change_fact[f.name]]
    level = [f for f in flist if not change_fact[f.name]]
    named_level = [f for f in named if not change_fact[f.name]]
    extra = []
    for f in flist:
        if not change_fact[f.name] or f in named:
            continue
        metric = [w for w in full_words[f.name] if w not in _CHANGE_WORDS]
        if metric:
            if any(_names_fact(clause, [w]) for w in metric):
                extra.append(f)
        elif len(level) == 1 and named_level == level:
            extra.append(f)
    pool = named + extra
    changes = [f for f in pool if change_fact[f.name]]
    others = [f for f in pool if not change_fact[f.name]]
    return changes + others if as_change else others + changes


def _names_fact(clause: str, words: list) -> bool:
    """True when the clause mentions the fact: a whole word, or a word it starts ("conv" in "conversion")."""
    if not words:
        return False
    low = clause.lower()
    return any(re.search(rf"\b{re.escape(w)}" + ("" if len(w) >= 4 else r"\b"), low) for w in words)


def _sentence_and_clause(text: str, start: int, end: int) -> tuple:
    """The sentence and clause around a number, and the number's offset inside the sentence."""
    s0 = 0
    for mm in _SENTENCE_END.finditer(text, 0, start):
        s0 = mm.end()
    mm = _SENTENCE_END.search(text, end)
    s1 = mm.start() + 1 if mm else len(text)
    sentence = text[s0:s1]
    pos = start - s0
    cuts = [0] + [c.end() for c in _CLAUSE_SPLIT.finditer(sentence)] + [len(sentence)]
    a = max(c for c in cuts if c <= pos)
    b = min([c.start() for c in _CLAUSE_SPLIT.finditer(sentence) if c.start() >= pos] + [len(sentence)])
    # Narrow to the words between this number and its neighbours, so "won 11 of 14 segments" ties
    # "segments" to 14, not to 11.
    n_end = pos + (end - start)
    for mm in _NUM.finditer(sentence, a, b):
        if mm.end() <= pos:
            a = max(a, mm.end())
        elif mm.start() >= n_end:
            b = min(b, mm.start())
            break
    return sentence, sentence[a:b], pos


def _direction(sentence: str, pos: int) -> Optional[str]:
    """Up or down from the nearest direction word before the number in its sentence (or just after it)."""
    best = None
    for rx, d in ((_DOWN, "down"), (_UP, "up")):
        for mm in rx.finditer(sentence):
            if mm.end() <= pos:
                dist = pos - mm.end()
            elif mm.start() >= pos and mm.start() - pos <= 25:
                dist = mm.start() - pos + 1000  # a word after the number counts only if none comes before
            else:
                continue
            if best is None or dist < best[0]:
                best = (dist, d)
    return best[1] if best else None


def _sig_digits(raw: str) -> int:
    digits = raw.replace(",", "").replace(".", "").lstrip("0")
    if "." not in raw:
        digits = digits.rstrip("0") or "0"  # "1,000" or "10" shows one significant figure
    return max(1, len(digits))


def _matches_any(f, candidates, tols, signs, rtol) -> bool:
    return any(abs(sg * c - fv) <= max(t, rtol * abs(fv)) + 1e-12 for fv in f.numbers() for c, t in zip(candidates, tols) for sg in signs)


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
