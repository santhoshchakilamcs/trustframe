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
    leak = {i.column for i in rep.by_kind("leakage")}
    assert "BMI" in leak and "noise" not in leak
    assert {"veg", "water"} <= set(rep.columns("fractional_scale"))
    assert rep.by_kind("synthetic_rows")
