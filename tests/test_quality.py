import numpy as np
import pandas as pd
import pytest

import trustframe as tf


@pytest.fixture
def churn():
    rng = np.random.default_rng(0)
    n = 600
    churned = rng.random(n) < 0.3
    df = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "tenure": rng.integers(1, 60, n),
            "monthly_spend": rng.normal(50, 10, n).round(2),
            "plan": rng.choice(["basic", "pro", "team"], n),
            "signup": pd.date_range("2022-01-01", periods=n, freq="D"),
            "churned": churned.astype(int),
        }
    )
    df["cancel_date"] = np.where(churned, "2024-05-01", None)
    df["refund_amount"] = np.where(churned, rng.uniform(5, 50, n), 0.0)
    df.loc[rng.choice(n, 30, replace=False), "tenure"] = -999
    df.loc[300:, "monthly_spend"] *= 100  # dollars -> cents
    df.loc[:9, "plan"] = "N/A"
    return df


def test_scan_finds_planted_problems(churn):
    rep = tf.scan(churn, target="churned", time_col="signup")
    kinds = {(i.kind, i.column) for i in rep}
    assert ("leakage", "cancel_date") in kinds
    assert ("leakage", "refund_amount") in kinds
    assert ("placeholder", "tenure") in kinds
    assert ("placeholder", "plan") in kinds
    assert ("unit_change", "monthly_spend") in kinds
    assert ("leakage", "tenure") not in kinds
    assert rep.high and rep.issues[0].severity == "high"
    assert "QualityReport" in str(rep)
    assert set(rep.to_frame().columns) == {"severity", "kind", "column", "message"}


def test_duplicates_and_types():
    df = pd.DataFrame(
        {
            "id": range(8),
            "name": ["Ann Lee", "ann lee", "Bob", "Bob", "Cy", "Di", "Ed", "Flo"],
            "city": ["NYC", "NYC ", "LA", "LA", "SF", "SF", "SF", "SF"],
            "amount": ["1", "1", "3", "4", "5", "6", "7", "oops"],
        }
    )
    df.loc[3, "amount"] = "3"
    df = pd.concat([df] * 2, ignore_index=True)
    df["id"] = range(len(df))
    rep = tf.scan(df)
    msgs = " ".join(i.message for i in rep)
    assert "apart from their ID" in msgs
    assert "normalizing case" in msgs
    assert any(i.kind == "type" and i.column == "amount" for i in rep)


def test_clean_data_is_quiet():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.choice(list("xyz"), 300), "y": rng.integers(0, 2, 300)})
    rep = tf.scan(df, target="y")
    assert len(rep) == 0, str(rep)


def test_bad_args():
    with pytest.raises(KeyError):
        tf.scan(pd.DataFrame({"a": [1]}), target="nope")
    with pytest.raises(ValueError):
        tf.scan(pd.DataFrame({"a": [1]}), checks=["nope"])


def test_cli(tmp_path, churn, capsys):
    from trustframe.cli import main

    p = tmp_path / "d.csv"
    churn.to_csv(p, index=False)
    code = main(["scan", str(p), "--target", "churned", "--fail-on", "high"])
    assert code == 1
    assert "leakage" in capsys.readouterr().out


def test_transaction_log_problems():
    rng = np.random.default_rng(5)
    n = 2000
    inv = [str(536000 + i // 4) for i in range(n)]
    qty = rng.integers(1, 12, n).astype(float)
    cancel = rng.random(n) < 0.03
    inv = [("C" + x) if c else x for x, c in zip(inv, cancel)]
    qty[cancel] *= -1
    qty[10] = 80995
    price = rng.uniform(0.5, 9, n).round(2)
    price[:15] = 0
    df = pd.DataFrame({"InvoiceNo": inv, "StockCode": [f"{20000 + i % 300}" + ("A" if i % 7 == 0 else "") for i in range(n)],
                       "Quantity": qty, "UnitPrice": price,
                       "CustomerID": np.where(rng.random(n) < 0.25, np.nan, rng.integers(12000, 18000, n))})
    rep = tf.scan(df)
    kinds = {(i.kind, i.column) for i in rep}
    assert ("code_prefix", "InvoiceNo") in kinds
    assert ("type", "StockCode") in kinds and next(i for i in rep if i.column == "StockCode").severity == "low"
    assert ("sign", "Quantity") in kinds and ("extreme", "Quantity") in kinds
    assert ("sign", "UnitPrice") in kinds
    assert ("missing", "CustomerID") in kinds


def test_multiclass_leakage_and_synthetic_rows():
    rng = np.random.default_rng(11)
    n = 1500
    height = rng.normal(1.7, 0.1, n)
    weight = rng.normal(80, 18, n)
    bmi = weight / height**2
    cls = np.select([bmi < 18.5, bmi < 25, bmi < 30, bmi < 35], ["under", "normal", "over", "obese1"], "obese2")
    real = rng.random(n) < 0.4
    veg = np.where(real, rng.integers(1, 4, n), rng.uniform(1, 3, n)).astype(float)
    water = np.where(real, rng.integers(1, 4, n), rng.uniform(1, 3, n)).astype(float)
    df = pd.DataFrame({"Height": height, "Weight": weight, "BMI": bmi, "veg": veg, "water": water,
                       "noise": rng.normal(size=n), "level": cls})
    rep = tf.scan(df, target="level")
    leak = {i.column: i.severity for i in rep.by_kind("leakage")}
    assert leak.get("BMI") == "high" and "noise" not in leak
    assert {"veg", "water"} <= set(rep.columns("fractional_scale"))
    assert rep.by_kind("synthetic_rows")


def test_placeholder_needs_a_gap_from_real_values():
    rng = np.random.default_rng(3)
    n = 400
    pct = np.r_[rng.integers(20, 99, n - 30), np.full(30, 99)]  # 99 is just the top of a 20-99 range
    scale = np.r_[rng.integers(1, 6, n - 30), np.full(30, 99)]  # 99 on a 1-5 scale is a code
    counts = np.r_[rng.integers(0, 100, n - 30), np.full(30, -1)]  # -1 in a never-negative column
    rep = tf.scan(pd.DataFrame({"pct": pct, "scale": scale, "counts": counts}))
    assert set(rep.columns("placeholder")) == {"scale", "counts"}


def test_fractional_scale_ignores_multipliers_shares_and_codes():
    rng = np.random.default_rng(4)
    n = 600
    df = pd.DataFrame(
        {
            "weekend_factor": np.where(rng.random(n) < 0.3, 1.12, 1.0),  # a multiplier: 1 or 1.12
            "share_pct": np.where(rng.random(n) < 0.3, rng.choice([0.0, 5.0], n), rng.uniform(0, 40, n).round(2)),
            "yrs_married": rng.choice([0.5, 2.5, 6.0, 9.0, 13.0, 23.0], n),  # coded midpoints
            "used_coupon": np.where(rng.random(n) < 0.9, rng.integers(0, 2, n), rng.uniform(0, 1, n)),  # 2 levels
            "log_spend": np.where(rng.random(n) < 0.4, 0.0, rng.uniform(1, 9, n)),
        }
    )
    rep = tf.scan(df)
    assert not rep.by_kind("fractional_scale") and not rep.by_kind("synthetic_rows")


def test_part_exceeds_whole():
    rng = np.random.default_rng(5)
    n = 300
    total = rng.integers(50, 500, n)
    completed = (total * rng.uniform(0.6, 0.95, n)).round()
    df = pd.DataFrame(
        {
            "Total_Orders": total,
            "Completed_Orders": completed,
            "CancelledOrders": total - completed,
            "gross_revenue_usd": total * 60.0,
            "net_revenue_usd": total * 52.0,
            "units": total * 2,
            "units_target": total * 3,  # a target, not a part: may exceed units
            "avg_order_value": rng.uniform(100, 900, n),  # not an amount of the same thing
            "price": rng.uniform(10, 20, n),
            "max_price": rng.uniform(20, 30, n),
        }
    )
    assert not tf.scan(df).by_kind("part_exceeds_whole")  # clean data stays quiet

    bad = df.copy()
    bad.loc[:2, "Completed_Orders"] = bad.loc[:2, "Total_Orders"] * 40  # three rows typed in the wrong unit
    issues = tf.scan(bad).by_kind("part_exceeds_whole")
    assert [i.column for i in issues] == ["Completed_Orders"]
    assert issues[0].details["whole"] == "Total_Orders" and issues[0].details["rows"] == 3
    assert issues[0].severity == "medium"

    bad.loc[:, "net_revenue_usd"] = bad["gross_revenue_usd"] * 1.5  # every row: probably swapped columns
    hit = {i.column: i for i in tf.scan(bad).by_kind("part_exceeds_whole")}
    assert hit["net_revenue_usd"].severity == "high" and hit["net_revenue_usd"].details["whole"] == "gross_revenue_usd"


def test_part_whole_small_table_lists_rows():
    df = pd.DataFrame({"total_units": [10, 20, 30.0], "cancelled_units": [1, 25, 3]})
    issues = tf.scan(df, checks=["part_whole"]).issues
    assert len(issues) == 1 and issues[0].severity == "high"
    assert "row 1: 25 vs 20" in issues[0].message
    big = pd.DataFrame({"total_units": [1_811_468] * 6, "cancelled_units": [15_115_761] * 6})
    msg = tf.scan(big, checks=["part_whole"]).issues[0].message
    assert "15,115,761" in msg and "e+" not in msg


def _unit_frame(kind):
    rng = np.random.default_rng(1)
    n = 400
    step = np.arange(n) >= 186
    units = rng.poisson(50, n) + 1
    price = rng.uniform(9, 11, n)
    df = pd.DataFrame({"day": pd.date_range("2025-01-01", periods=n)})
    if kind == "volume":
        u = units * np.where(step, 10, 1)
        df["units"], df["revenue"] = u, u * price
    else:
        df["units"], df["revenue"] = units, units * price * np.where(step, 100, 1)
    df["month"] = df["day"].dt.month
    return df


def test_unit_change_uses_amount_per_count():
    cents = tf.scan(_unit_frame("cents"), time_col="day", checks=["unit_change"]).issues
    assert [(i.column, i.severity) for i in cents] == [("revenue", "high")]
    assert "ratio of 'revenue' to 'units' jumps" in cents[0].message
    vol = tf.scan(_unit_frame("volume"), time_col="day", checks=["unit_change"]).issues
    assert len(vol) == 1 and vol[0].severity == "medium" and "volume really changed" in vol[0].message
    # a 1-12 month code wrapping from December to January is not a unit change
    assert all(i.column != "month" for i in cents + vol)


def test_leakage_auc_cutoff_spares_strong_real_predictors():
    rng = np.random.default_rng(0)
    n = 3000
    tenure = rng.uniform(0, 60, n)
    churned = (rng.random(n) < 1 / (1 + np.exp((tenure - 12) / 3))).astype(int)
    df = pd.DataFrame({"tenure_months": tenure, "churned": churned, "refund_after_cancel": churned + rng.normal(0, 0.01, n)})
    sev = {i.column: i.severity for i in tf.scan(df, target="churned", checks=["leakage"]).issues}
    assert sev["tenure_months"] == "medium"  # AUC ~0.98: strong, but not proof of leakage
    assert sev["refund_after_cancel"] == "high"
    # the multiclass path (BMI in the obesity data) is unchanged; see test_multiclass_leakage_and_synthetic_rows


def test_check_rules_reports_matched_broken_and_unknown():
    df = pd.DataFrame({
        "retailer": ["PlayStation Store", "PlayStation Store", "PlayStation Store", "Amazon", "PlayStation Store"],
        "platform": ["PlayStation 5", "Xbox Series X|S", "PlayStation 5", "Xbox Series X|S", None],
        "completed": [5, 6, 7, 8, 9], "total": [10, 5, 10, 10, 10],
    })
    rep = tf.check_rules(df, [
        ("retailer == 'PlayStation Store'", "platform == 'PlayStation 5'"),
        "completed <= total",
        ("retailer == 'Steam'", "platform == 'PC'"),
    ])
    r0, r1, r2 = rep.rules
    assert (r0["matched"], r0["broken"], r0["unknown"]) == (3, 1, 1)
    assert (r1["matched"], r1["broken"]) == (5, 1)
    assert r2["matched"] == 0 and not rep.ok
    s = rep.summary()
    assert "checked nothing" in s and "missing value" in s
    assert list(rep.broken_rows(0).index) == [1]
    with pytest.raises(ValueError):
        tf.check_rules(df, ["no_such_column > 1"])


def test_scan_survives_nested_columns():
    rng = np.random.default_rng(0)
    n = 80
    spend = rng.normal(50, 5, n)
    df = pd.DataFrame(
        {
            "customer_id": [f"c{i}" for i in range(n)],
            "tags": [[i % 3, "x"] for i in range(n)],  # lists: unhashable
            "payload": [{"k": i} for i in range(n)],  # dicts: unhashable
            "churned": (spend < 50).astype(int),  # spend decides the target
            "spend": spend,
        }
    )
    rep = tf.scan(df, target="churned")  # used to raise TypeError: unhashable type: 'list'
    assert isinstance(rep, tf.QualityReport) and rep.n_rows == n
    assert rep.by_kind("leakage")  # the column checks still ran
    assert [i.column for i in rep.by_kind("leakage")] == ["spend"]
    assert isinstance(tf.scan(df, target="tags"), tf.QualityReport)  # a nested target is skipped, not fatal


def test_scan_reports_duplicate_column_names():
    df = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0], "region": list("abcd")})
    repeated = pd.concat([df, df[["amount"]]], axis=1)  # amount, region, amount
    rep = tf.scan(repeated)  # used to raise AttributeError: 'DataFrame' object has no attribute 'dtype'
    hits = rep.by_kind("duplicate_columns")
    assert len(hits) == 1 and "amount" in hits[0].message
    assert rep.n_cols == 3  # the count reflects the frame as given
    assert any(i.kind == "constant" for i in tf.scan(pd.concat([df, df[["amount"]]], axis=1).assign(region="x")))


def test_bare_string_for_column_arguments():
    df = pd.DataFrame(
        {
            "q": ["Q1", "Q1", "Q2", "Q2"],
            "region": ["A", "B", "A", "B"],
            "revenue": [1.0, 2.0, 3.0, 4.0],
        }
    )
    # a single name where a list is expected used to be read letter by letter
    exp = tf.explain_change(df, "revenue", by="region", period_col="q", before="Q1", after="Q2")
    assert exp.segments["segment"].tolist() == ["A", "B"]
    assert tf.scan(df, checks="missing").issues == []  # used to fail on checks ['m', 'i', 's', ...]
    rng = np.random.default_rng(0)
    n = 100
    leaky = pd.DataFrame(
        {
            "customer": [f"c{i}" for i in range(n)],
            "churned": (rng.random(n) < 0.5).astype(int),
            "spend": rng.normal(size=n),
        }
    )
    rep = tf.scan(leaky, target="churned", checks="leakage", id_columns="customer")
    assert [i.column for i in rep.by_kind("id_column")] == ["customer"]
