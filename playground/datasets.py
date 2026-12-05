"""Public datasets used by the playground. Files are cached in ./data and downloaded on first use."""
from __future__ import annotations

import functools
import os
import urllib.request

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SOURCES = {
    "titanic": {
        "file": "titanic.csv",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv",
        "about": "891 Titanic passengers (seaborn-data). Target: survived.",
    },
    "penguins": {
        "file": "penguins.csv",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv",
        "about": "344 Palmer penguins (seaborn-data), with a few missing measurements.",
    },
    "telco_churn": {
        "file": "telco_churn.csv",
        "url": "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        "about": "7,043 telecom customers (IBM sample). Target: Churn.",
    },
    "northwind_orders": {
        "file": "northwind_orders.csv",
        "url": "https://raw.githubusercontent.com/graphql-compose/graphql-compose-examples/master/examples/northwind/data/csv/orders.csv",
        "about": "830 Northwind orders, one row per order, with freight cost.",
    },
    "northwind_order_details": {
        "file": "northwind_order_details.csv",
        "url": "https://raw.githubusercontent.com/graphql-compose/graphql-compose-examples/master/examples/northwind/data/csv/order_details.csv",
        "about": "2,155 Northwind order lines, several per order.",
    },
    "northwind_customers": {
        "file": "northwind_customers.csv",
        "url": "https://raw.githubusercontent.com/graphql-compose/graphql-compose-examples/master/examples/northwind/data/csv/customers.csv",
        "about": "91 Northwind customers.",
    },
    "gapminder": {
        "file": "gapminder.json",
        "url": "https://cdn.jsdelivr.net/npm/vega-datasets@2/data/gapminder.json",
        "about": "62 countries every 5 years 1955-2005 (vega-datasets): population, life expectancy, fertility.",
    },
    "lalonde": {
        "file": "lalonde.csv",
        "url": "https://vincentarelbundock.github.io/Rdatasets/csv/MatchIt/lalonde.csv",
        "about": "LaLonde (1986) job-training data, observational version: 185 trainees vs 429 non-experimental controls. Outcome: 1978 earnings.",
    },
    "organ_donations": {
        "file": "organ_donations.csv",
        "url": "https://vincentarelbundock.github.io/Rdatasets/csv/causaldata/organ_donations.csv",
        "about": "Organ-donor registration rates for 27 US states by quarter; California changed its sign-up form in Q3 2011.",
    },
}

GAPMINDER_REGIONS = {
    0: "South Asia",
    1: "Europe & Central Asia",
    2: "Sub-Saharan Africa",
    3: "Americas",
    4: "East Asia & Pacific",
    5: "Middle East & North Africa",
}


def _path(name: str) -> str:
    info = SOURCES[name]
    path = os.path.join(DATA_DIR, info["file"])
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        tmp = path + ".part"
        urllib.request.urlretrieve(info["url"], tmp)
        os.replace(tmp, path)
    return path


@functools.lru_cache(maxsize=None)
def _load(name: str) -> pd.DataFrame:
    path = _path(name)
    df = pd.read_json(path) if path.endswith(".json") else pd.read_csv(path)
    if name == "gapminder":
        df["region"] = df["cluster"].map(GAPMINDER_REGIONS)
    if "rownames" in df.columns:
        df = df.drop(columns="rownames")
    return df


def load(name: str) -> pd.DataFrame:
    """A fresh copy of a dataset (so endpoints can't change the cached original)."""
    if name not in SOURCES:
        raise KeyError(name)
    return _load(name).copy()


def northwind_revenue() -> pd.DataFrame:
    """One row per order line with revenue and the order's date, country and employee."""
    orders = load("northwind_orders")
    lines = load("northwind_order_details")
    lines["revenue"] = lines["unitPrice"] * lines["quantity"] * (1 - lines["discount"])
    df = lines.merge(orders[["orderID", "orderDate", "shipCountry", "employeeID", "shipVia"]], on="orderID", how="left")
    df["orderDate"] = pd.to_datetime(df["orderDate"])
    df["quarter"] = df["orderDate"].dt.to_period("Q").astype(str)
    df["employee"] = "employee " + df["employeeID"].astype(str)
    df["shipper"] = df["shipVia"].map({1: "Speedy Express", 2: "United Package", 3: "Federal Shipping"})
    return df
