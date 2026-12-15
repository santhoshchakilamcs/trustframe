"""Known issues 7-10 (noise reduction and leftovers) and the two docs notes.

Every test here fails on 0.2.2 and should pass once its fix lands. The lint_chart judgment
call (#10) has no agreed expected result yet, so it has no test.
"""
import re

import numpy as np
import pandas as pd

import trustframe as tf


# --------------------------------------------------------------------------- 7. merge repeated issues


def test_zero_notes_on_the_same_rows_are_one_issue(breast_cancer):
    """Six columns are zero on the same 13 rows: one note naming all six, not six notes."""
    zero_cols = [c for c in breast_cancer.columns if c != "target" and (breast_cancer[c] == 0).sum() == 13]
    assert len(zero_cols) == 6

    zero = [i for i in tf.scan(breast_cancer, target="target").by_kind("sign") if "zero" in i.message]
    assert len(zero) == 1, [str(i) for i in zero]
    assert all(c in zero[0].message or c in (zero[0].details.get("columns") or []) for c in zero_cols)


def test_text_number_column_gets_one_issue(telco):
    """TotalCharges: one line about the ' ' placeholders blocking conversion, not a type and a placeholder issue."""
    about = [i for i in tf.scan(telco, target="Churn") if i.column == "TotalCharges"]
    assert len(about) == 1, [str(i) for i in about]


def test_constant_columns_are_one_issue():
    df = pd.DataFrame({
        "x": np.arange(100),
        "country": "US",
        "currency": "USD",
        "version": 3,
    })
    constant = tf.scan(df).by_kind("constant")
    assert len(constant) == 1, [str(i) for i in constant]
    for c in ("country", "currency", "version"):
        assert c in constant[0].message


# --------------------------------------------------------------------------- 8. duplicates after dropping the ID column


def test_duplicates_without_id_that_look_like_real_people_are_low(telco):
    """The 22 rows identical apart from customerID are tenure-1 customers on standard plans: likely real people."""
    dup = [i for i in tf.scan(telco, target="Churn").by_kind("duplicates") if "ID" in i.message]
    assert dup, "duplicates-after-ID issue missing"
    assert dup[0].severity == "low", str(dup[0])
    assert "real" in dup[0].message.lower(), str(dup[0])


# --------------------------------------------------------------------------- 9. leakage on physical predictors


def test_several_equally_strong_numeric_predictors_are_not_medium_leakage(diamonds):
    """carat, x, y and z all score |Spearman| 0.96 for price: a real relationship, not a leak."""
    leak = tf.scan(diamonds, target="price").by_kind("leakage")
    loud = [str(i) for i in leak if i.severity in ("high", "medium")]
    assert not loud, loud


# --------------------------------------------------------------------------- 10. still open from before


def test_diabetes_s4_is_not_a_rating_scale(diabetes_raw):
    """s4 (total/HDL cholesterol ratio) has 66 distinct values; it is a measurement, not a 7-level scale."""
    assert diabetes_raw["s4"].nunique() == 66
    flagged = tf.scan(diabetes_raw, target="target").columns("fractional_scale")
    assert "s4" not in flagged


def test_join_check_has_summary():
    left = pd.DataFrame({"k": [1, 2, 3]})
    right = pd.DataFrame({"k": [1, 2, 2]})
    jc = tf.check_join(left, right, on="k")
    assert callable(getattr(jc, "summary", None))
    assert jc.summary() == str(jc)


def test_e_value_returns_named_fields():
    res = tf.e_value(2.0, 4.0, ci=(1.0, 3.0))
    assert hasattr(res, "_fields"), type(res)
    point, ci = res  # still unpacks like the old (e_point, e_ci) tuple
    assert point > ci > 1


# --------------------------------------------------------------------------- docs only


def test_verify_text_docs_mention_derived_numbers():
    """"4 times as likely" or "fell 55 points" are unsupported unless added as facts."""
    doc = tf.verify_text.__doc__
    assert re.search(r"derived", doc, re.I), "verify_text docs do not mention derived numbers"


def test_parity_docs_mention_groupby_dropping_missing_keys():
    """pandas groupby drops missing keys by default (dropna=True); Polars and DuckDB keep them."""
    import trustframe.parity as parity

    doc = " ".join(filter(None, [parity.__doc__, parity.check_parity.__doc__, parity.compare.__doc__]))
    assert "dropna" in doc, "parity docs do not mention groupby dropping missing keys"
