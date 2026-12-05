import pytest

import trustframe as tf


def make_report():
    r = tf.Report("Q3 review")
    r.add("revenue", 1_234_567, fmt="money", source="finance.q3")
    r.add("growth", -0.12, fmt="pct", ci=(-0.15, -0.09), caveat="Refunds still pending are excluded")
    r.add("conv", tf.proportion_ci(30, 1000), fmt="pct")
    r.section("Summary")
    r.write("Revenue was {revenue}, a change of {growth|ci}. Conversion was {conv}.")
    r.write("Method: bootstrap over orders.", detail=True)
    return r


def test_render_markdown_and_exec():
    r = make_report()
    md = r.render()
    assert "$1.23M" in md and "-12.0% (95% CI -15.0% to -9.0%)[^1]" in md
    assert "## Caveats" in md and "Refunds still pending" in md
    assert "## Facts" in md and "finance.q3" in md and "Method:" in md
    ex = r.render(audience="exec")
    assert "Method:" not in ex and "## Facts" not in ex and "Refunds" in ex


def test_render_html_escapes(tmp_path):
    r = tf.Report("A <b> test")
    r.add("x", 5)
    r.write("x is {x} & <script>")
    h = r.render("html")
    assert "&lt;script&gt;" in h and "<script>" not in h
    p = r.save(str(tmp_path / "r.html"))
    assert open(p).read().startswith("<!DOCTYPE html>")


def test_unknown_fact():
    r = tf.Report("t")
    r.write("value {nope}")
    with pytest.raises(tf.UnknownFactError):
        r.render()


def test_verify_text():
    r = make_report()
    text = "In 2024 Q3 revenue reached $1.2M, falling 12% (could be as bad as 15%). Conversion was 3%, and churn hit 7.5%."
    v = r.verify(text)
    by = {c["text"]: c["supported"] for c in v.claims}
    assert by["$1.2M"] and by["12%"] and by["15%"] and by["3%"]
    assert by["7.5%"] is False
    assert "2024" not in by
    assert not v.ok and len(v.unsupported) == 1
    assert tf.verify_text("We sold 1,500 units", {"units": 1500}).ok


def test_lint_chart():
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib

    matplotlib.use("Agg")
    fig, (a1, a2) = plt.subplots(1, 2)
    a1.bar(["a", "b"], [100, 105])
    a1.set_ylim(95, 106)
    a2.pie([1] * 8)
    issues = tf.lint_chart(fig)
    text = " ".join(issues)
    assert "not 0" in text and "8 slices" in text and "no axis labels" in text
    fig2, ax = plt.subplots()
    ax.bar(["a", "b"], [1, 2])
    ax.set_ylabel("orders")
    assert tf.lint_chart(ax) == []
    plt.close("all")


def test_verify_percentage_points():
    facts = {"effect": -0.0225}
    assert tf.verify_text("the rate fell 2.2 points", facts).ok
    assert tf.verify_text("a drop of 2.25 percentage points", facts).ok
    assert not tf.verify_text("a drop of 3.1 points", facts).ok


def test_compact_markers_and_match_detail():
    r = tf.Report("t")
    r.add("x", 10, caveat=["a", "b", "c"], source="table.x")
    r.write("x is {x}")
    assert "<sup>[1-3]</sup>" in r.render("html")
    v = r.verify("we saw 10 items")
    assert v.claims[0]["fact_value"] == 10 and "table.x" in str(v)
