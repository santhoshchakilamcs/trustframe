"""Trace pandas operations and flag silent analysis bugs.

Analyses written quickly (by people or by LLM agents) fail silently: a join that
multiplies rows, a ``dropna`` that throws away 40% of the data, a filter on
``"Active"`` when the data says ``"active"``. ``audit()`` watches the pandas
operations run inside it, records row counts for each, and warns when one looks
like one of these bugs.

    >>> import trustframe as tf
    >>> with tf.audit() as log:
    ...     out = orders.merge(customers, on="customer_id")
    >>> print(log)

``check_join`` inspects two tables *before* you join them.
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import os
import re
import sys
import threading
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

import pandas as pd

__all__ = [
    "audit",
    "audited",
    "AuditLog",
    "Event",
    "Thresholds",
    "TrustWarning",
    "TrustError",
    "check_join",
    "JoinCheck",
]

_PKG_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
_PANDAS_DIR = os.path.dirname(os.path.abspath(pd.__file__)) + os.sep


class TrustWarning(UserWarning):
    """Emitted when a traced operation looks like a silent analysis bug."""


class TrustError(RuntimeError):
    """Raised instead of a warning when ``audit(strict=True)``."""


@dataclass
class Thresholds:
    """When a traced operation is worth a warning."""

    #: dropna / drop_duplicates / inner join losing more than this share of rows
    drop_warn: float = 0.2
    #: a join growing the left table by more than this share (0 = any growth)
    fanout_warn: float = 0.0
    #: warn when a filter removes more than this share; off by default since filtering is usually intended
    filter_drop_warn: Optional[float] = None


@dataclass
class Event:
    """One traced operation."""

    op: str
    rows_in: int
    rows_out: int
    detail: str = ""
    location: str = ""
    warnings: list = field(default_factory=list)

    @property
    def change(self) -> int:
        return self.rows_out - self.rows_in

    @property
    def ok(self) -> bool:
        return not self.warnings


class AuditLog:
    """Everything traced inside one ``audit()`` block."""

    def __init__(self, thresholds: Thresholds, warn: bool = True, strict: bool = False):
        self.thresholds = thresholds
        self.warn = warn
        self.strict = strict
        self.events: list[Event] = []

    def _record(self, event: Event) -> None:
        self.events.append(event)
        for w in event.warnings:
            msg = f"[{event.op}] {w}" + (f" (at {event.location})" if event.location else "")
            if self.strict:
                raise TrustError(msg)
            if self.warn:
                warnings.warn(msg, TrustWarning, stacklevel=4)

    @property
    def warnings(self) -> list[str]:
        return [f"[{e.op}] {w}" for e in self.events for w in e.warnings]

    @property
    def ok(self) -> bool:
        return all(e.ok for e in self.events)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "op": e.op,
                    "rows_in": e.rows_in,
                    "rows_out": e.rows_out,
                    "change": e.change,
                    "location": e.location,
                    "detail": e.detail,
                    "warnings": "; ".join(e.warnings),
                }
                for e in self.events
            ],
            columns=["op", "rows_in", "rows_out", "change", "location", "detail", "warnings"],
        )

    def summary(self) -> str:
        if not self.events:
            return "AuditLog: no traced operations."
        lines = [f"AuditLog: {len(self.events)} operations, {len(self.warnings)} warnings"]
        for i, e in enumerate(self.events, 1):
            flag = "!!" if e.warnings else "  "
            loc = f" @ {e.location}" if e.location else ""
            lines.append(f"{flag} {i:>3}. {e.op:<16} {e.rows_in:>10,} -> {e.rows_out:>10,}{loc}")
            for w in e.warnings:
                lines.append(f"         ! {w}")
        return "\n".join(lines)

    __str__ = summary

    def __repr__(self) -> str:
        return f"<AuditLog events={len(self.events)} warnings={len(self.warnings)}>"

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)


# --------------------------------------------------------------------------- join statistics


def _aslist(x) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _has_cols(df: pd.DataFrame, cols: list) -> bool:
    try:
        return bool(cols) and all(c in df.columns for c in cols)
    except TypeError:
        return False


def _key_index(df: pd.DataFrame, keys: list) -> pd.Index:
    if keys == ["__index__"]:
        return df.index.to_flat_index() if isinstance(df.index, pd.MultiIndex) else df.index
    if len(keys) == 1:
        return pd.Index(df[keys[0]])
    return pd.MultiIndex.from_frame(df[keys]).to_flat_index()


@dataclass
class JoinCheck:
    """What a join between two tables will do, computed before running it."""

    left_keys: list
    right_keys: list
    left_rows: int
    right_rows: int
    relationship: str
    left_match_rate: float
    right_match_rate: float
    inner_rows: int
    left_join_rows: int
    duplicated_right_keys: int
    duplicated_left_keys: int
    null_keys: bool
    normalized_match_rate: Optional[float] = None
    warnings: list = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            f"JoinCheck {self.left_keys} -> {self.right_keys}: {self.relationship}",
            f"  left rows {self.left_rows:,}, right rows {self.right_rows:,}",
            f"  left rows with a match: {self.left_match_rate:.1%}; right rows with a match: {self.right_match_rate:.1%}",
            f"  expected rows: inner {self.inner_rows:,}, left {self.left_join_rows:,}",
        ]
        lines += [f"  ! {w}" for w in self.warnings]
        return "\n".join(lines)

    def summary(self) -> str:
        """The same text as ``str(check)``, named like the other results' ``summary()``."""
        return str(self)


def _join_stats(lidx: pd.Index, ridx: pd.Index, lkeys, rkeys, th: Thresholds) -> JoinCheck:
    n_l, n_r = len(lidx), len(ridx)
    lmatch = lidx.isin(ridx)
    rmatch = ridx.isin(lidx)
    lrate = float(lmatch.mean()) if n_l else 1.0
    rrate = float(rmatch.mean()) if n_r else 1.0
    lc = pd.Series(lidx).value_counts(dropna=False)
    rc = pd.Series(ridx).value_counts(dropna=False)
    common = lc.index.intersection(rc.index)
    inner = int((lc.reindex(common) * rc.reindex(common)).sum())
    left_rows = inner + int((~lmatch).sum())
    dup_r = int((rc > 1).sum())
    dup_l = int((lc > 1).sum())
    rel = {(False, False): "1:1", (True, False): "many:1", (False, True): "1:many", (True, True): "many:many"}[
        (dup_l > 0, dup_r > 0)
    ]
    null_keys = bool(pd.isna(pd.Series(lidx.tolist(), dtype=object)).any()) and bool(
        pd.isna(pd.Series(ridx.tolist(), dtype=object)).any()
    ) if len(lkeys) == 1 else False

    warns = []
    if dup_r:
        warns.append(
            f"{dup_r:,} key value(s) appear more than once in the right table, so matching left rows are "
            "duplicated; sums over left-table columns will be over-counted"
        )
    if rel == "many:many":
        warns.append("many-to-many join: both sides have duplicate keys")
    if null_keys:
        warns.append("both tables contain null keys; pandas matches NaN to NaN, unlike SQL")

    norm_rate = None
    if 1 - lrate > th.drop_warn and len(lkeys) == 1 and n_l and n_r:
        try:
            ln = pd.Index(pd.Series(lidx).astype(str).str.strip().str.lower())
            rn = pd.Index(pd.Series(ridx).astype(str).str.strip().str.lower())
            norm_rate = float(ln.isin(rn).mean())
            if norm_rate - lrate > 0.1:
                warns.append(
                    f"keys match far better after lowercasing/stripping whitespace ({norm_rate:.0%} vs {lrate:.0%}); "
                    "check key formatting"
                )
        except Exception:
            norm_rate = None
    return JoinCheck(
        left_keys=list(lkeys),
        right_keys=list(rkeys),
        left_rows=n_l,
        right_rows=n_r,
        relationship=rel,
        left_match_rate=lrate,
        right_match_rate=rrate,
        inner_rows=inner,
        left_join_rows=left_rows,
        duplicated_right_keys=dup_r,
        duplicated_left_keys=dup_l,
        null_keys=null_keys,
        normalized_match_rate=norm_rate,
        warnings=warns,
    )


def check_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on=None,
    left_on=None,
    right_on=None,
    *,
    thresholds: Optional[Thresholds] = None,
) -> JoinCheck:
    """Describe what joining ``left`` and ``right`` will do, without running the join.

    Reports the relationship (1:1, many:1, 1:many, many:many), match rates,
    expected row counts for inner and left joins, duplicated or null keys, and
    keys that only match after normalizing case and whitespace.
    """
    th = thresholds or Thresholds()
    if on is not None:
        lk = rk = _aslist(on)
    elif left_on is not None and right_on is not None:
        lk, rk = _aslist(left_on), _aslist(right_on)
    else:
        lk = rk = [c for c in left.columns if c in right.columns]
    if not _has_cols(left, lk) or not _has_cols(right, rk):
        raise KeyError(f"join keys not found: left {lk}, right {rk}")
    if len(lk) != len(rk):
        raise ValueError("left_on and right_on must have the same length")
    return _join_stats(_key_index(left, lk), _key_index(right, rk), lk, rk, th)


# --------------------------------------------------------------------------- analyzers


def _resolve_merge_keys(left, right, p) -> Optional[tuple[list, list]]:
    if p.get("left_index") and p.get("right_index"):
        return ["__index__"], ["__index__"]
    if p.get("left_index") or p.get("right_index"):
        if p.get("left_index") and _has_cols(right, _aslist(p.get("right_on"))):
            return ["__index__"], _aslist(p.get("right_on"))
        if p.get("right_index") and _has_cols(left, _aslist(p.get("left_on"))):
            return _aslist(p.get("left_on")), ["__index__"]
        return None
    if p.get("on") is not None:
        lk = rk = _aslist(p["on"])
    elif p.get("left_on") is not None and p.get("right_on") is not None:
        lk, rk = _aslist(p["left_on"]), _aslist(p["right_on"])
    else:
        lk = rk = [c for c in left.columns if c in right.columns]
    if _has_cols(left, lk) and _has_cols(right, rk) and len(lk) == len(rk):
        return lk, rk
    return None


def _join_event(op, left, right, how, keys, result, th) -> Event:
    n_l, n_r, n_out = len(left), len(right), len(result)
    warns: list[str] = []
    stats = None
    if keys is not None and how != "cross":
        lk, rk = keys
        try:
            stats = _join_stats(_key_index(left, lk), _key_index(right, rk), lk, rk, th)
        except Exception:
            stats = None
    base = n_r if how == "right" else n_l
    if how in ("inner", "left", "right") and base and n_out > base * (1 + th.fanout_warn):
        msg = f"join increased rows from {base:,} to {n_out:,} (x{n_out / base:.2f})"
        if stats and stats.duplicated_right_keys and how != "right":
            msg += (
                f"; {stats.duplicated_right_keys:,} key value(s) are duplicated in the right table, "
                "so sums over left-table columns will be double-counted"
            )
        warns.append(msg)
    if stats:
        unmatched = 1 - stats.left_match_rate
        if how == "inner" and unmatched > th.drop_warn:
            warns.append(f"inner join dropped {unmatched:.0%} of left rows that had no match")
        if how == "left" and unmatched > th.drop_warn:
            warns.append(f"{unmatched:.0%} of left rows found no match; their right-table columns are now NaN")
        if how in ("inner", "left") and stats.null_keys:
            warns.append("both tables contain null keys; pandas matches NaN to NaN, unlike SQL")
        for w in stats.warnings:
            if w.startswith("keys match far better"):
                warns.append(w)
        if stats.relationship == "many:many" and not any("join increased" in w for w in warns):
            warns.append("many-to-many join: both sides have duplicate keys")
    elif how == "inner" and n_l and n_out < n_l * (1 - th.drop_warn):
        warns.append(f"inner join kept only {n_out / n_l:.0%} of left rows")
    detail = f"how={how}, keys={keys[0] if keys else '?'}, left={n_l:,}, right={n_r:,}"
    return Event(op, n_l, n_out, detail, warnings=warns)


def _an_merge(p, result, th):
    left = p.get("left", p.get("self"))
    right = p["right"]
    if isinstance(right, pd.Series):
        right = right.to_frame()
    if not isinstance(left, pd.DataFrame) or not isinstance(result, pd.DataFrame):
        return None
    how = p.get("how", "inner")
    return _join_event("merge", left, right, how, _resolve_merge_keys(left, right, p), result, th)


def _an_join(p, result, th):
    left, other = p["self"], p["other"]
    if isinstance(other, pd.Series):
        other = other.to_frame()
    if not isinstance(other, pd.DataFrame):
        return None
    on = p.get("on")
    keys = (_aslist(on), ["__index__"]) if on is not None and _has_cols(left, _aslist(on)) else (
        ["__index__"],
        ["__index__"],
    )
    return _join_event("join", left, other, p.get("how", "left"), keys, result, th)


def _out_len(p, result):
    return len(p["self"]) if result is None else len(result)


def _an_dropna(p, result, th, n_before):
    df = p["self"]
    if not isinstance(df, pd.DataFrame) or (p.get("axis", 0) not in (0, "index")):
        return None
    n_out = _out_len(p, result)
    warns = []
    if n_before and (n_before - n_out) / n_before > th.drop_warn:
        msg = f"dropna removed {n_before - n_out:,} rows ({(n_before - n_out) / n_before:.0%})"
        if result is not None:
            subset = _aslist(p.get("subset")) or list(df.columns)
            nulls = df[subset].isna().sum().sort_values(ascending=False)
            if len(nulls) and nulls.iloc[0] > 0:
                msg += f"; column {nulls.index[0]!r} alone has {int(nulls.iloc[0]):,} nulls (consider subset=)"
        warns.append(msg)
    return Event("dropna", n_before, n_out, f"subset={p.get('subset')}", warnings=warns)


def _an_drop_duplicates(p, result, th, n_before):
    if not isinstance(p["self"], pd.DataFrame):
        return None
    n_out = _out_len(p, result)
    warns = []
    if n_before and (n_before - n_out) / n_before > th.drop_warn:
        warns.append(f"drop_duplicates removed {(n_before - n_out) / n_before:.0%} of rows")
    return Event("drop_duplicates", n_before, n_out, f"subset={p.get('subset')}", warnings=warns)


_EQ_RE = re.compile(r"`?(\w+)`?\s*==\s*(['\"])(.*?)\2")


def _filter_warnings(df, n_before, n_out, th, expr=None, pairs=()):
    warns = []
    if n_before > 0 and n_out == 0:
        msg = "filter returned 0 rows" + (f" for {expr!r}" if expr else "")
        pairs = list(pairs) + ([(col, val) for col, _, val in _EQ_RE.findall(expr)] if expr else [])
        if pairs:
            for col, val in dict.fromkeys(pairs):
                if col in df.columns and (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])):
                    vals = df[col].dropna().astype(str)
                    near = vals[vals.str.strip().str.lower() == val.strip().lower()].unique()[:3]
                    if len(near):
                        msg += f"; {col!r} contains {', '.join(map(repr, near))} (case/whitespace differs)"
        warns.append(msg)
    elif th.filter_drop_warn is not None and n_before and (n_before - n_out) / n_before > th.filter_drop_warn:
        warns.append(f"filter removed {(n_before - n_out) / n_before:.0%} of rows")
    return warns


def _an_query(p, result, th, n_before):
    df = p["self"]
    n_out = _out_len(p, result)
    return Event("query", n_before, n_out, str(p.get("expr")), warnings=_filter_warnings(df, n_before, n_out, th, str(p.get("expr"))))


def _an_getitem(p, result, th, n_before):
    df, key = p["self"], p["key"]
    if not isinstance(result, pd.DataFrame):
        return None
    is_mask = (isinstance(key, pd.Series) and key.dtype == bool) or (
        hasattr(key, "dtype") and getattr(key, "dtype", None) == bool and getattr(key, "ndim", 0) == 1
    )
    if not is_mask or len(key) != n_before:
        return None
    n_out = len(result)
    pairs = [(col, val) for m, col, val in getattr(_state, "eq_masks", []) if m is key]
    detail = " & ".join(f"{c} == {v!r}" for c, v in pairs) or "boolean mask"
    warns = _filter_warnings(df, n_before, n_out, th, pairs=pairs)
    if pairs:
        warns = [w.replace("filter returned 0 rows", f"filter returned 0 rows for {detail!r}", 1) for w in warns]
    return Event("filter", n_before, n_out, detail, warnings=warns)


def _wrap_series_eq(original: Callable) -> Callable:
    """Remember ``series == "text"`` masks so a filter on them can suggest the value with other case or spaces."""

    @functools.wraps(original)
    def wrapper(self, other):
        result = original(self, other)
        if _ACTIVE and isinstance(other, str) and self.name is not None and isinstance(result, pd.Series):
            masks = getattr(_state, "eq_masks", [])
            masks.append((result, self.name, other))
            _state.eq_masks = masks[-16:]  # only recent comparisons; keeps memory bounded
        return result

    wrapper.__trustframe_wrapped__ = True  # type: ignore[attr-defined]
    return wrapper


def _an_concat(p, result, th, n_before):
    objs = p.get("objs")
    if isinstance(objs, dict):
        objs = list(objs.values())
    objs = [o for o in (objs or []) if isinstance(o, pd.DataFrame)]
    if not objs or not isinstance(result, pd.DataFrame) or p.get("axis", 0) not in (0, "index"):
        return None
    rows_in = sum(len(o) for o in objs)
    warns = []
    colsets = [set(o.columns) for o in objs]
    if len({frozenset(c) for c in colsets}) > 1 and p.get("join", "outer") == "outer":
        union = set().union(*colsets)
        partial = sorted(str(c) for c in union if not all(c in s for s in colsets))
        new_nans = int(result.isna().to_numpy().sum()) - sum(int(o.isna().to_numpy().sum()) for o in objs)
        warns.append(
            f"inputs have different columns; concat filled {max(new_nans, 0):,} cells with NaN "
            f"(columns not in every input: {partial[:8]})"
        )
    return Event("concat", rows_in, len(result), f"{len(objs)} frames", warnings=warns)


# --------------------------------------------------------------------------- patching machinery

_state = threading.local()
_LOCK = threading.RLock()
_ACTIVE: list[AuditLog] = []
_ORIGINALS: list[tuple[Any, str, Any]] = []


def _depth() -> int:
    return getattr(_state, "depth", 0)


def _caller_location() -> str:
    f = sys._getframe(2)
    while f is not None:
        fn = os.path.abspath(f.f_code.co_filename)
        if not fn.startswith(_PKG_DIR) and not fn.startswith(_PANDAS_DIR):
            return f"{os.path.basename(fn)}:{f.f_lineno}"
        f = f.f_back
    return ""


def _internal_caller() -> bool:
    name = sys._getframe(2).f_globals.get("__name__", "")
    return name == "pandas" or name.startswith(("pandas.", "trustframe."))


def _make_wrapper(original: Callable, analyzer: Callable, needs_before: bool) -> Callable:
    try:
        sig = inspect.signature(original)
    except (TypeError, ValueError):  # pragma: no cover
        sig = None

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if not _ACTIVE or _depth() > 0 or sig is None or _internal_caller():
            return original(*args, **kwargs)
        n_before = len(args[0]) if args and isinstance(args[0], pd.DataFrame) else 0
        _state.depth = _depth() + 1
        try:
            result = original(*args, **kwargs)
        finally:
            _state.depth -= 1
        try:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            p = dict(bound.arguments)
            p.update(p.pop("kwargs", {}) or {})
            th = _ACTIVE[-1].thresholds
            event = analyzer(p, result, th, n_before) if needs_before else analyzer(p, result, th)
        except Exception:
            event = None  # tracing must never break user code
        if event is not None:
            event.location = _caller_location()
            for log in list(_ACTIVE):
                log._record(event)
        return result

    wrapper.__trustframe_wrapped__ = True  # type: ignore[attr-defined]
    return wrapper


_TARGETS = [
    (pd, "merge", _an_merge, False),
    (pd.DataFrame, "merge", _an_merge, False),
    (pd.DataFrame, "join", _an_join, False),
    (pd.DataFrame, "dropna", _an_dropna, True),
    (pd.DataFrame, "drop_duplicates", _an_drop_duplicates, True),
    (pd.DataFrame, "query", _an_query, True),
    (pd.DataFrame, "__getitem__", _an_getitem, True),
    (pd, "concat", _an_concat, True),
]


def _wrap_loc_getitem(original: Callable) -> Callable:
    """Trace ``df.loc[mask]`` and ``df.loc[mask, cols]`` like ``df[mask]``."""

    @functools.wraps(original)
    def wrapper(self, key):
        if not _ACTIVE or _depth() > 0 or _internal_caller():
            return original(self, key)
        df = getattr(self, "obj", None)
        n_before = len(df) if isinstance(df, pd.DataFrame) else 0
        _state.depth = _depth() + 1
        try:
            result = original(self, key)
        finally:
            _state.depth -= 1
        if not isinstance(df, pd.DataFrame) or type(self).__name__ != "_LocIndexer":
            return result  # .iloc shares this method; only .loc filters by label/mask
        try:
            rows = key[0] if isinstance(key, tuple) else key
            event = _an_getitem({"self": df, "key": rows}, result, _ACTIVE[-1].thresholds, n_before)
        except Exception:
            event = None  # tracing must never break user code
        if event is not None:
            event.op = "loc filter"
            event.location = _caller_location()
            for log in list(_ACTIVE):
                log._record(event)
        return result

    wrapper.__trustframe_wrapped__ = True  # type: ignore[attr-defined]
    return wrapper


def _install() -> None:
    for owner, name, analyzer, needs_before in _TARGETS:
        original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
        _ORIGINALS.append((owner, name, original))
        setattr(owner, name, _make_wrapper(original, analyzer, needs_before))
    # Series inherits __eq__; None marks "delete the override" on uninstall.
    _ORIGINALS.append((pd.Series, "__eq__", pd.Series.__dict__.get("__eq__")))
    pd.Series.__eq__ = _wrap_series_eq(pd.Series.__eq__)
    loc = pd.core.indexing._LocIndexer
    _ORIGINALS.append((loc, "__getitem__", loc.__dict__.get("__getitem__")))
    loc.__getitem__ = _wrap_loc_getitem(loc.__getitem__)


def _uninstall() -> None:
    while _ORIGINALS:
        owner, name, original = _ORIGINALS.pop()
        if original is None:
            delattr(owner, name)
        else:
            setattr(owner, name, original)
    _state.eq_masks = []


@contextlib.contextmanager
def audit(
    *,
    warn: bool = True,
    strict: bool = False,
    thresholds: Optional[Thresholds] = None,
    **threshold_overrides,
) -> Iterator[AuditLog]:
    """Trace pandas operations inside the block.

    Traced: ``pd.merge``, ``DataFrame.merge/join/dropna/drop_duplicates/query``,
    boolean-mask filtering with ``df[mask]``, ``df.loc[mask]`` or ``df.loc[mask, cols]``,
    and ``pd.concat``. A filter that returns no rows suggests the value with different case
    or spaces, for ``query("col == 'x'")`` and for ``df[df.col == "x"]``. Each one is logged with
    its row counts; suspicious ones also emit a :class:`TrustWarning`
    (``warn=False`` silences them, ``strict=True`` raises :class:`TrustError`).

    Keyword overrides go to :class:`Thresholds`, e.g. ``audit(drop_warn=0.05)``.
    Functions imported directly (``from pandas import merge``) before entering
    the block are not traced.
    """
    th = thresholds or Thresholds(**threshold_overrides)
    log = AuditLog(th, warn=warn, strict=strict)
    with _LOCK:
        if not _ACTIVE:
            _install()
        _ACTIVE.append(log)
    try:
        yield log
    finally:
        with _LOCK:
            _ACTIVE.remove(log)
            if not _ACTIVE:
                _uninstall()


def audited(func: Optional[Callable] = None, **audit_kwargs):
    """Decorator form of :func:`audit`. The log is attached as ``func.last_audit``."""

    def deco(f):
        @functools.wraps(f)
        def inner(*args, **kwargs):
            with audit(**audit_kwargs) as log:
                try:
                    return f(*args, **kwargs)
                finally:
                    inner.last_audit = log  # type: ignore[attr-defined]

        inner.last_audit = None  # type: ignore[attr-defined]
        return inner

    return deco(func) if func is not None else deco
