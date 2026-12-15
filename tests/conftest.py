"""Shared fixtures: public datasets used by the known-issue tests.

The CSVs are downloaded once and cached. Set ``TRUSTFRAME_TEST_DATA`` to a folder to choose
where (default ``~/.cache/trustframe-test-data``). A test that needs a dataset is skipped when
it cannot be downloaded, so the suite still runs offline.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

_URLS = {
    "taxis.csv": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
    "diamonds.csv": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv",
    "telco.csv": "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
}


def _cache_dir() -> Path:
    d = Path(os.environ.get("TRUSTFRAME_TEST_DATA", Path.home() / ".cache" / "trustframe-test-data"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _csv(name: str, **read_kwargs) -> pd.DataFrame:
    path = _cache_dir() / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(_URLS[name], tmp)
        except Exception as exc:  # offline, blocked, moved
            pytest.skip(f"could not download {name}: {exc}")
        tmp.replace(path)
    return pd.read_csv(path, **read_kwargs)


@pytest.fixture(scope="session")
def taxis() -> pd.DataFrame:
    return _csv("taxis.csv", parse_dates=["pickup", "dropoff"])


@pytest.fixture(scope="session")
def diamonds() -> pd.DataFrame:
    return _csv("diamonds.csv")


@pytest.fixture(scope="session")
def telco() -> pd.DataFrame:
    return _csv("telco.csv")


@pytest.fixture(scope="session")
def breast_cancer() -> pd.DataFrame:
    datasets = pytest.importorskip("sklearn.datasets")
    return datasets.load_breast_cancer(as_frame=True).frame


@pytest.fixture(scope="session")
def diabetes_raw() -> pd.DataFrame:
    datasets = pytest.importorskip("sklearn.datasets")
    return datasets.load_diabetes(as_frame=True, scaled=False).frame
