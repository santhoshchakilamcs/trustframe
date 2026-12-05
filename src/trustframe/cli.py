"""Command line: ``trustframe scan data.csv --target churned --time signup_date``."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from . import __version__
from .quality import scan


def _read(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith((".parquet", ".pq")):
        return pd.read_parquet(path)
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if p.endswith(".json"):
        return pd.read_json(path)
    if p.endswith((".tsv", ".tab")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="trustframe", description="Trustworthy data analysis checks.")
    ap.add_argument("--version", action="version", version=f"trustframe {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="scan a data file for leakage, placeholders, unit changes, duplicates...")
    s.add_argument("path")
    s.add_argument("--target", help="column you will predict or explain (enables leakage checks)")
    s.add_argument("--time", dest="time_col", help="column that orders rows in time (enables unit-change checks)")
    s.add_argument("--json", action="store_true", help="print issues as JSON")
    s.add_argument("--fail-on", choices=["high", "medium", "low", "never"], default="never",
                   help="exit with status 1 if an issue at this severity or worse is found")
    args = ap.parse_args(argv)

    report = scan(_read(args.path), target=args.target, time_col=args.time_col)
    if args.json:
        print(json.dumps([{"severity": i.severity, "kind": i.kind, "column": None if i.column is None else str(i.column),
                           "message": i.message} for i in report], indent=2))
    else:
        print(report)
    order = ["high", "medium", "low"]
    if args.fail_on != "never":
        worst = order[: order.index(args.fail_on) + 1]
        if any(i.severity in worst for i in report):
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
