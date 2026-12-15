"""Check that the same analysis gives the same answer on different backends.

Moving from pandas to Polars, DuckDB or Spark (or letting an LLM translate the
code) is where results silently change: NaN vs NULL, integer division, sort
order, float rounding, dropped rows. ``compare`` diffs two result tables
tolerantly; ``check_parity`` runs several implementations of one analysis and
diffs every result against the first.

    >>> res = tf.check_parity(df, {
    ...     "pandas": lambda d: d.groupby("region", as_index=False)["revenue"].sum(),
    ...     "polars": ("polars", lambda d: d.group_by("region").agg(pl.col("revenue").sum())),
    ...     "duckdb": "SELECT region, SUM(revenue) AS revenue FROM df GROUP BY region",
    ... }, keys=["region"])
    >>> res.assert_all_equal()
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = ["compare", "check_parity", "sql", "to_pandas", "ParityReport", "ParityResults"]


def to_pandas(obj: Any) -> pd.DataFrame:
    """Convert pandas, Polars, PyArrow, DuckDB results, dicts or records to a pandas DataFrame."""
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, pd.Series):
        return obj.to_frame()
    mod = type(obj).__module__
    if mod.startswith("polars"):
        if hasattr(obj, "collect"):
            obj = obj.collect()
        try:
            return obj.to_pandas()
        except Exception:  # pragma: no cover - pyarrow missing
            return pd.DataFrame(obj.to_dict(as_series=False))
    if mod.startswith("duckdb") and hasattr(obj, "df"):
        return obj.df()
    if hasattr(obj, "to_pandas"):
        return obj.to_pandas()
    if hasattr(obj, "toPandas"):  # Spark
        return obj.toPandas()
    return pd.DataFrame(obj)


def _sort_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    keys = {}
    for i, c in enumerate(df.columns):
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.to_numpy(dtype=float, na_value=np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                mag = np.where((v == 0) | ~np.isfinite(v), 0, np.floor(np.log10(np.abs(np.where(v == 0, 1, v)))))
            keys[i] = np.round(v / 10**mag, 6) * 10**mag  # round to ~7 significant digits so float noise does not reorder rows
        else:
            keys[i] = s.astype(str).where(s.notna(), "￿")
    return pd.DataFrame(keys, index=df.index)


def _canonical(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or df.shape[1] == 0:
        return df.reset_index(drop=True)
    k = _sort_key_frame(df)
    order = k.sort_values(list(k.columns), na_position="last", kind="mergesort").index
    return df.loc[order].reset_index(drop=True)


@dataclass
class ParityReport:
    """Differences between two result tables."""

    names: tuple
    shape: tuple
    issues: list = field(default_factory=list)
    column_mismatches: dict = field(default_factory=dict)
    null_mismatches: dict = field(default_factory=dict)
    dtype_differences: list = field(default_factory=list)
    examples: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def equal(self) -> bool:
        return not self.issues

    def __bool__(self) -> bool:
        return self.equal

    def summary(self) -> str:
        a, b = self.names
        (ra, ca), (rb, cb) = self.shape
        head = f"{a} ({ra:,}x{ca}) vs {b} ({rb:,}x{cb}): " + ("EQUAL" if self.equal else f"{len(self.issues)} difference(s)")
        lines = [head] + [f"  ! {i}" for i in self.issues]
        if self.dtype_differences:
            lines.append("  dtypes differ (not counted as a difference): " + ", ".join(f"{c}: {x} vs {y}" for c, x, y in self.dtype_differences[:8]))
        if not self.examples.empty:
            lines.append("  examples:")
            lines += ["    " + ln for ln in self.examples.to_string(index=False).splitlines()]
        return "\n".join(lines)

    __str__ = summary

    def assert_equal(self) -> None:
        if not self.equal:
            raise AssertionError(self.summary())


def _values_mismatch(a: pd.Series, b: pd.Series, rtol: float, atol: float):
    na_a, na_b = a.isna().to_numpy(), b.isna().to_numpy()
    null_diff = na_a != na_b
    num = (
        pd.api.types.is_numeric_dtype(a)
        and pd.api.types.is_numeric_dtype(b)
        and not (pd.api.types.is_bool_dtype(a) and pd.api.types.is_bool_dtype(b))
    )
    if num:
        av = a.to_numpy(dtype=float, na_value=np.nan)
        bv = b.to_numpy(dtype=float, na_value=np.nan)
        val_diff = ~np.isclose(av, bv, rtol=rtol, atol=atol, equal_nan=True) & ~null_diff
    else:
        both = ~na_a & ~na_b
        ea = a.astype(object).to_numpy()
        eb = b.astype(object).to_numpy()
        val_diff = np.zeros(len(a), dtype=bool)
        for i in np.flatnonzero(both):
            try:
                val_diff[i] = not bool(ea[i] == eb[i])
            except Exception:
                val_diff[i] = str(ea[i]) != str(eb[i])
    return null_diff, val_diff


def compare(
    left: Any,
    right: Any,
    *,
    keys: Optional[Sequence[str]] = None,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    check_order: bool = False,
    check_dtype: bool = False,
    names: tuple = ("left", "right"),
    max_examples: int = 5,
) -> ParityReport:
    """Tolerantly diff two result tables.

    Rows are matched on ``keys`` when given, otherwise both tables are sorted
    canonically (unless ``check_order=True``). Floats are compared with
    ``rtol``/``atol``; all null flavours (None, NaN, NaT, pd.NA, SQL NULL)
    count as equal to each other but not to a value.
    """
    L, R = to_pandas(left), to_pandas(right)
    rep = ParityReport(names=tuple(names), shape=(L.shape, R.shape))
    a_name, b_name = names
    only_l = [c for c in L.columns if c not in R.columns]
    only_r = [c for c in R.columns if c not in L.columns]
    if only_l:
        rep.issues.append(f"columns only in {a_name}: {only_l}")
    if only_r:
        rep.issues.append(f"columns only in {b_name}: {only_r}")
    shared = [c for c in L.columns if c in R.columns]
    for c in shared:
        if str(L[c].dtype) != str(R[c].dtype):
            rep.dtype_differences.append((c, str(L[c].dtype), str(R[c].dtype)))
    if check_dtype and rep.dtype_differences:
        rep.issues.append(f"dtype differences: {rep.dtype_differences}")
    if len(L) != len(R):
        rep.issues.append(f"row counts differ: {len(L):,} vs {len(R):,}")

    row_label = "row"
    if keys:
        keys = list(keys)
        miss = [k for k in keys if k not in shared]
        if miss:
            raise KeyError(f"key columns missing from one side: {miss}")
        for nm, d in ((a_name, L), (b_name, R)):
            dups = int(d.duplicated(keys).sum())
            if dups:
                rep.issues.append(f"{dups:,} duplicate key rows in {nm}")
        Lk = L.drop_duplicates(keys).set_index(keys)
        Rk = R.drop_duplicates(keys).set_index(keys)
        only_a = Lk.index.difference(Rk.index)
        only_b = Rk.index.difference(Lk.index)
        if len(only_a):
            rep.issues.append(f"{len(only_a):,} key(s) only in {a_name}, e.g. {list(only_a[:3])}")
        if len(only_b):
            rep.issues.append(f"{len(only_b):,} key(s) only in {b_name}, e.g. {list(only_b[:3])}")
        common = Lk.index.intersection(Rk.index)
        vcols = [c for c in shared if c not in keys]
        A = Lk.loc[common, vcols].reset_index()
        B = Rk.loc[common, vcols].reset_index()
        labels = A[keys].astype(str).agg("|".join, axis=1) if keys else None
        row_label = "|".join(keys)
    else:
        A = L[shared].reset_index(drop=True) if check_order else _canonical(L[shared])
        B = R[shared].reset_index(drop=True) if check_order else _canonical(R[shared])
        n = min(len(A), len(B))
        A, B = A.iloc[:n].reset_index(drop=True), B.iloc[:n].reset_index(drop=True)
        labels = pd.Series(range(n)).astype(str)
        vcols = shared

    examples = []
    for c in vcols:
        null_diff, val_diff = _values_mismatch(A[c], B[c], rtol, atol)
        nn, nv = int(null_diff.sum()), int(val_diff.sum())
        if nn:
            rep.null_mismatches[c] = nn
            hint = ""
            empties = (A[c].astype(str) == "").to_numpy() | (B[c].astype(str) == "").to_numpy()
            if (empties & null_diff).any():
                hint = " (empty string on one side, null on the other)"
            rep.issues.append(f"column {c!r}: {nn:,} row(s) null on one side only{hint}")
        if nv:
            rep.column_mismatches[c] = nv
            rep.issues.append(f"column {c!r}: {nv:,} value mismatch(es)")
        bad = np.flatnonzero(null_diff | val_diff)
        for i in bad[: max(0, max_examples - len(examples))]:
            examples.append({row_label: labels.iloc[i], "column": c, a_name: A[c].iloc[i], b_name: B[c].iloc[i]})
    rep.examples = pd.DataFrame(examples)
    return rep


def sql(query: str, **tables: Any) -> pd.DataFrame:
    """Run SQL with DuckDB over in-memory tables: ``sql("select * from df", df=frame)``."""
    try:
        import duckdb  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("trustframe.sql needs duckdb: pip install 'trustframe[sql]'") from exc
    con = duckdb.connect()
    try:
        for name, t in tables.items():
            con.register(name, t if type(t).__module__.startswith(("pandas", "polars", "pyarrow")) else to_pandas(t))
        return con.execute(query).df()
    finally:
        con.close()


@dataclass
class ParityResults:
    reference: str
    reports: dict
    timings: dict
    outputs: dict

    @property
    def all_equal(self) -> bool:
        return all(r.equal for r in self.reports.values())

    def summary(self) -> str:
        lines = [f"Parity against {self.reference!r}: " + ("all equal" if self.all_equal else "DIFFERENCES FOUND")]
        w = max(len(n) for n in self.timings)
        lines.append(f"  {self.reference:<{w}}  reference  {self.timings[self.reference] * 1000:9.1f} ms")
        for name, r in self.reports.items():
            lines.append(f"  {name:<{w}}  {'equal' if r.equal else 'DIFFERS':<9}  {self.timings[name] * 1000:9.1f} ms")
        for name, r in self.reports.items():
            if not r.equal:
                lines += ["", r.summary()]
        return "\n".join(lines)

    __str__ = summary

    def assert_all_equal(self) -> None:
        if not self.all_equal:
            raise AssertionError(self.summary())


Impl = Union[Callable, str, tuple]


def _convert(data: pd.DataFrame, backend: str):
    if backend == "pandas":
        return data.copy()
    if backend == "polars":
        import polars as pl  # type: ignore

        return pl.from_pandas(data)
    if backend in ("arrow", "pyarrow"):
        import pyarrow as pa  # type: ignore

        return pa.Table.from_pandas(data, preserve_index=False)
    raise ValueError(f"unknown backend {backend!r}; use 'pandas', 'polars', 'arrow' or an SQL string")


def check_parity(
    data: Any,
    implementations: dict,
    *,
    keys: Optional[Sequence[str]] = None,
    **compare_kwargs,
) -> ParityResults:
    """Run several implementations of one analysis and diff each against the first.

    Each implementation is one of:

    * a callable taking a pandas DataFrame,
    * ``("polars", fn)`` or ``("arrow", fn)``: ``fn`` receives the data converted to that backend,
    * an SQL string run by DuckDB, where the data is the table ``df``.

    A common real difference: pandas ``groupby`` drops rows whose key is missing by default
    (``dropna=True``), while Polars ``group_by`` and SQL ``GROUP BY`` keep them as a null group.
    When the comparison reports an extra null-key row, that is a correct catch; use
    ``groupby(..., dropna=False)`` if the missing group should count.
    """
    if not implementations:
        raise ValueError("give at least one implementation")
    base = to_pandas(data)
    outputs, timings = {}, {}
    for name, impl in implementations.items():
        if isinstance(impl, str):
            t0 = time.perf_counter()
            out = sql(impl, df=base)
        else:
            backend, fn = impl if isinstance(impl, tuple) else ("pandas", impl)
            inp = _convert(base, backend)
            t0 = time.perf_counter()
            out = fn(inp)
        timings[name] = time.perf_counter() - t0
        outputs[name] = to_pandas(out)
    names = list(outputs)
    ref = names[0]
    reports = {n: compare(outputs[ref], outputs[n], keys=keys, names=(ref, n), **compare_kwargs) for n in names[1:]}
    return ParityResults(ref, reports, timings, outputs)
