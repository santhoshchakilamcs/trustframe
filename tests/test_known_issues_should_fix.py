"""Known issues 4-6 (missed problems).

Every test here fails on 0.2.2 and should pass once its fix lands.
"""
import trustframe as tf


def _names(issue, col) -> bool:
    """The issue is about ``col``: its own column, or one of several it merges."""
    return issue.column == col or col in (issue.details.get("columns") or [])


# --------------------------------------------------------------------------- 4. zeros and extreme values


def test_scan_flags_zeros_set_apart_from_the_rest(diamonds):
    """20 zero depths (z) are 0.04% of rows, under the old count floor, but the smallest nonzero z is 1.07."""
    zero = [i for i in tf.scan(diamonds).by_kind("sign") if _names(i, "z") and "zero" in i.message]
    assert zero, "zero depths (z == 0) not flagged"
    assert "20 zero" in zero[0].message


def test_scan_flags_extremes_with_a_large_gap_to_the_next_value(diamonds):
    """y = 58.9 and z = 31.8 sit more than 3x above the next value, though under 50x the percentile range."""
    extreme = tf.scan(diamonds).by_kind("extreme")
    y = [i for i in extreme if _names(i, "y")]
    z = [i for i in extreme if _names(i, "z")]
    assert y and "58.9" in y[0].message, extreme
    assert z and "31.8" in z[0].message, extreme


# --------------------------------------------------------------------------- 5. leakage on text columns at the cutoff


def test_scan_flags_a_category_with_a_certain_outcome(taxis):
    """Cash rides are 0% tipped across about 1,800 rows, so payment gives the answer away for those rows."""
    df = taxis.assign(tipped=taxis["tip"] > 0).drop(columns=["tip", "total"])
    assert (df.loc[df["payment"] == "cash", "tipped"] == False).all()  # noqa: E712

    leak = tf.scan(df, target="tipped").columns("leakage")
    assert "payment" in leak


# --------------------------------------------------------------------------- 6. audit hint for boolean filters


def test_audit_case_hint_for_boolean_mask_filter(telco):
    """df[df.col == "x"] gets the same "case/whitespace differs" hint that query() gets."""
    with tf.audit(warn=False) as log:
        out = telco[telco.Churn == "yes"]
    assert len(out) == 0

    filters = [e for e in log.events if e.op == "filter"]
    assert filters, [e.op for e in log.events]
    warnings = " ".join(w for e in filters for w in e.warnings)
    assert "'Yes'" in warnings, warnings


def test_audit_logs_an_empty_loc_filter():
    import pandas as pd

    df = pd.DataFrame({"tenure": range(1, 73), "Churn": ["Yes", "No"] * 36})
    with tf.audit(warn=False) as log:
        empty = df.loc[df.tenure > 100]
        hinted = df.loc[df.Churn == "yes", ["tenure"]]
        df.iloc[:3]
    assert len(empty) == 0 and len(hinted) == 0
    warnings = [w for e in log.events for w in e.warnings]
    assert any("0 rows" in w for w in warnings), log.events
    assert any("'Yes'" in w for w in warnings), log.events
    assert len(log.events) == 2  # .iloc is not a filter and is not traced
