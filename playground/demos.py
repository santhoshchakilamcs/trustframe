"""Each demo runs trustframe on a public dataset. The app shows a demo's source code next to its result.

A demo returns (summary_text, details_dict). Register one with @demo(...).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import trustframe as tf
from datasets import load, northwind_revenue

DEMOS: dict = {}


def demo(slug: str, group: str, title: str, datasets: list, look_for: str):
    def deco(fn):
        DEMOS[slug] = {"slug": slug, "group": group, "title": title, "datasets": datasets, "look_for": look_for, "fn": fn}
        return fn

    return deco


def _audit_details(log):
    return {"events": log.to_frame().to_dict(orient="records")}


# =========================================================================== 3. data quality


@demo("scan-titanic", "Data quality (gap #3)", "Scan Titanic for leakage and data problems", ["titanic"],
      "HIGH leakage on 'alive': it is just 'survived' written as yes/no, so a model using it would score 100% and be useless. "
      "Also 'deck' is 77% missing, and 107 rows are exact duplicates (passengers with identical attributes).")
def scan_titanic():
    df = load("titanic")
    report = tf.scan(df, target="survived")
    return str(report), {"issues": report.to_frame().to_dict(orient="records")}


@demo("scan-telco", "Data quality (gap #3)", "Scan Telco churn: numbers hiding as text", ["telco_churn"],
      "'TotalCharges' is stored as text because 11 new customers have a blank ' ' instead of a number. "
      "No leakage is reported, which is correct for this dataset (a negative control).")
def scan_telco():
    df = load("telco_churn")
    report = tf.scan(df, target="Churn")
    return str(report), {"issues": report.to_frame().to_dict(orient="records")}


@demo("scan-penguins", "Data quality (gap #3)", "Scan Penguins (control: clean data)", ["penguins"],
      "Nothing, or almost nothing. A clean dataset should not produce false alarms.")
def scan_penguins():
    df = load("penguins")
    report = tf.scan(df, target="species")
    return str(report), {"issues": report.to_frame().to_dict(orient="records")}


# =========================================================================== 5. silent pandas bugs


@demo("trace-fanout", "Silent pandas bugs (gap #5)", "Join fan-out double-counts Northwind freight", ["northwind_orders", "northwind_order_details"],
      "Each order has several lines, so joining orders to lines repeats the order's freight on every line. "
      "The audit warns that rows grew 830 -> 2,155; total freight looks like ~207k instead of the true ~65k.")
def trace_fanout():
    orders = load("northwind_orders")
    lines = load("northwind_order_details")
    with tf.audit(warn=False) as log:
        joined = orders.merge(lines, on="orderID")
        wrong_total = joined["freight"].sum()
    true_total = orders["freight"].sum()
    text = f"{log}\n\nTrue freight total: {true_total:,.2f}\nFreight total after the join: {wrong_total:,.2f} (x{wrong_total / true_total:.2f})"
    return text, {**_audit_details(log), "true_freight": true_total, "freight_after_join": wrong_total}


@demo("check-join", "Silent pandas bugs (gap #5)", "check_join: inspect a join before running it", ["northwind_orders", "northwind_order_details", "northwind_customers"],
      "orders -> order lines is 1:many (fan-out warning); orders -> customers is many:1 with every order matched (safe).")
def check_join():
    orders = load("northwind_orders")
    a = tf.check_join(orders, load("northwind_order_details"), on="orderID")
    b = tf.check_join(orders, load("northwind_customers"), on="customerID")
    return f"{a}\n\n{b}", {"orders_to_lines": a.__dict__, "orders_to_customers": b.__dict__}


@demo("trace-key-case", "Silent pandas bugs (gap #5)", "Join keys that differ only by case (simulated CRM export)", ["northwind_orders", "northwind_customers"],
      "Simulated: the customer table came from a system that lowercases IDs ('alfki' vs 'ALFKI'). "
      "The inner join silently returns 0 rows; the audit says the keys would match after lowercasing.")
def trace_key_case():
    orders = load("northwind_orders")
    crm = load("northwind_customers")
    crm["customerID"] = crm["customerID"].str.lower()  # simulated export quirk
    with tf.audit(warn=False) as log:
        joined = orders.merge(crm, on="customerID", how="inner")
    return f"{log}\n\nRows after join: {len(joined)}", _audit_details(log)


@demo("trace-dropna", "Silent pandas bugs (gap #5)", "dropna() throws away most of Titanic", ["titanic"],
      "'deck' is missing for 77% of passengers, so a bare dropna() keeps only ~180 of 891 rows. "
      "The audit names 'deck' as the culprit and suggests subset=.")
def trace_dropna():
    df = load("titanic")
    with tf.audit(warn=False) as log:
        clean = df.dropna()
    survival_before, survival_after = df["survived"].mean(), clean["survived"].mean()
    text = (f"{log}\n\nSurvival rate before dropna: {survival_before:.1%}; after: {survival_after:.1%} "
            "(the surviving rows are mostly first-class passengers with a known deck, so the sample is now biased)")
    return text, {**_audit_details(log), "survival_before": survival_before, "survival_after": survival_after}


@demo("trace-empty-filter", "Silent pandas bugs (gap #5)", "Filter that matches nothing because of capitalisation", ["titanic"],
      "query(\"embark_town == 'southampton'\") returns 0 rows; the audit points out the data says 'Southampton'.")
def trace_empty_filter():
    df = load("titanic")
    with tf.audit(warn=False) as log:
        southampton = df.query("embark_town == 'southampton'")
        rate = southampton["survived"].mean()
    return f"{log}\n\nSurvival rate computed on the filtered rows: {rate}  (NaN: averaged over nothing)", _audit_details(log)


@demo("trace-concat", "Silent pandas bugs (gap #5)", "Stacking two exports whose columns were renamed (simulated)", ["telco_churn"],
      "Simulated: the second half of Telco arrives with 'MonthlyCharges' renamed to 'monthly_charges'. "
      "concat silently creates both columns, each half-empty; the audit counts the NaN cells it created.")
def trace_concat():
    df = load("telco_churn")
    part1 = df.iloc[:3500]
    part2 = df.iloc[3500:].rename(columns={"MonthlyCharges": "monthly_charges"})  # simulated schema drift
    with tf.audit(warn=False) as log:
        both = pd.concat([part1, part2], ignore_index=True)
    avg = both["MonthlyCharges"].mean()
    return f"{log}\n\nAverage MonthlyCharges now computed on only {both['MonthlyCharges'].notna().sum():,} of {len(both):,} rows: {avg:.2f}", _audit_details(log)


@demo("trace-clean", "Silent pandas bugs (gap #5)", "A correct pipeline (control)", ["northwind_orders", "northwind_customers"],
      "Two operations logged and zero warnings: a many:1 left join that keeps every order, and a filter.")
def trace_clean():
    orders = load("northwind_orders")
    customers = load("northwind_customers")
    with tf.audit(warn=False) as log:
        enriched = orders.merge(customers[["customerID", "companyName"]], on="customerID", how="left")
        german = enriched[enriched["shipCountry"] == "Germany"]
    return f"{log}\n\nGerman orders: {len(german)}", _audit_details(log)


# =========================================================================== 4. why did a metric change?


@demo("explain-northwind", "Why did a metric change? (gap #4)", "Northwind revenue: Q1 1997 vs Q1 1998", ["northwind_orders", "northwind_order_details"],
      "Revenue more than doubled (+116%). Every segment grew, so the ranking shows where the growth came from: "
      "United Package shipments contributed half of it, and among countries Germany led. The drill-down goes one level further.")
def explain_northwind():
    df = northwind_revenue()
    exp = tf.explain_change(df, "revenue", by=["shipCountry", "employee", "shipper"],
                            period_col="quarter", before="1997Q1", after="1998Q1")
    top = exp.top(10)[["dimension", "segment", "before", "after", "contribution", "share_of_change"]]
    return f"{exp}\n\nTop 10 segments:\n{top.round(1).to_string(index=False)}", {"top": top.to_dict(orient="records"), "path": exp.path}


@demo("explain-gapminder-pop", "Why did a metric change? (gap #4)", "World population 1955 -> 2005 (62 countries)", ["gapminder"],
      "Total population of these countries roughly doubled. Expect South Asia and East Asia & Pacific to dominate, "
      "with India and China as the drill-down.")
def explain_gapminder_pop():
    df = load("gapminder")
    exp = tf.explain_change(df, "pop", by=["region", "country"], period_col="year", before=1955, after=2005)
    top = exp.top(8)[["dimension", "segment", "contribution", "share_of_change"]]
    return f"{exp}\n\n{top.to_string(index=False)}", {"top": top.to_dict(orient="records"), "path": exp.path}


@demo("explain-gapminder-life", "Why did a metric change? (gap #4)", "Population-weighted life expectancy 1955 -> 2005: rate vs mix", ["gapminder"],
      "A ratio metric (sum of life expectancy x population / sum of population). Each region's contribution splits into a "
      "rate effect (people there live longer) and a mix effect (the region's share of world population changed, measured against "
      "the world average). Look at South Asia: big rate gains, but its growing share of a below-average region pulls the mix "
      "effect negative. Europe shrinks in share while above average, so its mix effect is negative too.")
def explain_gapminder_life():
    df = load("gapminder")
    df["life_x_pop"] = df["life_expect"] * df["pop"]
    exp = tf.explain_change(df, ("life_x_pop", "pop"), by=["region"], period_col="year", before=1955, after=2005)
    cols = ["segment", "before", "after", "weight_before", "weight_after", "rate_effect", "mix_effect", "contribution"]
    table = exp.segments[cols].round(3)
    return f"{exp}\n\n{table.to_string(index=False)}", {"segments": table.to_dict(orient="records")}


# =========================================================================== 6. causal effects


LALONDE_CONFOUNDERS = ["age", "educ", "race", "married", "nodegree", "re74", "re75"]


@demo("causal-lalonde", "Causal effects (gap #6)", "Did job training raise earnings? (LaLonde)", ["lalonde"],
      "A famous trap. The naive difference says training LOWERED earnings (about -$635), because trainees were "
      "disadvantaged to begin with. Adjusting flips the sign. The randomized experiment found about +$1,800. "
      "Also look at the warnings: poor overlap and leftover imbalance, which are exactly why this dataset is hard.")
def causal_lalonde():
    df = load("lalonde")
    res = tf.estimate_effect(df, treatment="treat", outcome="re78", confounders=LALONDE_CONFOUNDERS)
    return str(res), {"estimates": res.estimates.to_dict(orient="records"), "balance": res.balance.round(3).to_dict(orient="records"),
                      "warnings": res.warnings, "experimental_benchmark": 1794}


@demo("causal-lalonde-placebo", "Causal effects (gap #6)", "Placebo test on LaLonde", ["lalonde"],
      "Shuffles who got training 300 times and re-estimates each time (regression adjustment, which gives +$1.55k on the real data). "
      "A small permutation p-value means the real effect stands out from shuffled noise.")
def causal_lalonde_placebo():
    df = load("lalonde")
    res = tf.placebo_test(df, "treat", "re78", LALONDE_CONFOUNDERS, n_permutations=300)
    return str(res), {"actual": res.actual, "p_value": res.p_value}


@demo("did-organ", "Causal effects (gap #6)", "Did California's new form change organ-donor sign-ups? (diff-in-diff)", ["organ_donations"],
      "California changed its sign-up form in Q3 2011 (quarter 4 here). Compared with 26 other states, its rate fell "
      "about 2.2 points. That matches the textbook answer (The Effect, ch. 18). The pre-trend test should pass.")
def did_organ():
    df = load("organ_donations")
    df["treated"] = (df["State"] == "California").astype(int)
    df["post"] = (df["Quarter_Num"] >= 4).astype(int)
    res = tf.diff_in_diff(df, "Rate", treated="treated", post="post", unit="State", time="Quarter_Num")
    return str(res), {"estimate": res.estimate, "ci": res.ci, "pretrend": res.pretrend, "means": res.means.to_dict()}


@demo("did-organ-placebo", "Causal effects (gap #6)", "Same diff-in-diff, fake policy date (placebo)", ["organ_donations"],
      "Uses only quarters before the real change and pretends it happened in quarter 3. The estimate should be near 0 "
      "with a CI covering 0. If it weren't, the main result would be suspect.")
def did_organ_placebo():
    df = load("organ_donations")
    df = df[df["Quarter_Num"] <= 3].copy()
    df["treated"] = (df["State"] == "California").astype(int)
    df["post"] = (df["Quarter_Num"] >= 3).astype(int)
    res = tf.diff_in_diff(df, "Rate", treated="treated", post="post", unit="State")
    return str(res), {"estimate": res.estimate, "ci": res.ci}


# =========================================================================== 8. backend parity


@demo("parity-penguins", "Same answer on every backend? (gap #8)", "Average penguin weight: pandas vs Polars vs SQL", ["penguins"],
      "Two penguins have no weight recorded. pandas, correct Polars and SQL AVG agree. Two plausible-looking translations "
      "do not: Polars with fill_null(0) and SQL SUM/COUNT(*) both treat missing as 0 and understate Adelie and Gentoo.")
def parity_penguins():
    impls = {"pandas": lambda d: d.groupby("species", as_index=False)["body_mass_g"].mean()}
    try:
        import polars as pl

        impls["polars"] = ("polars", lambda d: d.group_by("species").agg(pl.col("body_mass_g").mean()))
        impls["polars (buggy: fill_null(0))"] = ("polars", lambda d: d.group_by("species").agg(pl.col("body_mass_g").fill_null(0).mean()))
    except ImportError:
        pass
    try:
        import duckdb  # noqa: F401

        impls["sql AVG"] = "SELECT species, AVG(body_mass_g) AS body_mass_g FROM df GROUP BY species"
        impls["sql (buggy: SUM/COUNT(*))"] = "SELECT species, SUM(body_mass_g) / COUNT(*) AS body_mass_g FROM df GROUP BY species"
    except ImportError:
        pass
    res = tf.check_parity(load("penguins"), impls, keys=["species"])
    return str(res), {"all_equal": res.all_equal, "outputs": {k: v.to_dict(orient="records") for k, v in res.outputs.items()}}


# =========================================================================== 9. uncertainty


@demo("ci-titanic", "Uncertainty (gap #9)", "Titanic survival rates with error bars", ["titanic"],
      "Each class's survival rate gets a Wilson interval; the female-minus-male gap and the median fare get bootstrap intervals. "
      "Note how wide the intervals are for small groups.")
def ci_titanic():
    df = load("titanic")
    rows = []
    for cls, g in df.groupby("class"):
        iv = tf.proportion_ci(int(g["survived"].sum()), len(g))
        rows.append(f"  {cls:<7} n={len(g):>3}  survival {iv}")
    gap = tf.bootstrap_ci(df, lambda d: d.loc[d.sex == "female", "survived"].mean() - d.loc[d.sex == "male", "survived"].mean())
    fare = tf.bootstrap_ci(df["fare"], np.median)
    text = "Survival by class:\n" + "\n".join(rows) + f"\n\nFemale minus male survival: {gap}\nMedian fare: {fare}"
    return text, {"gap": list(gap), "median_fare": list(fare)}


def _weak_labeler(seed: int):
    """A deliberately mediocre 'AI labeler': logistic regression on 2 features trained on 80 rows."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression

    data = load_breast_cancer(as_frame=True)
    X, y = data.data[["mean radius", "mean texture"]], (data.target == 0).astype(int)  # 1 = malignant
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    train, rest = idx[:80], idx[80:]
    model = LogisticRegression(max_iter=1000).fit(X.iloc[train], y.iloc[train])
    pred = model.predict(X.iloc[rest])
    return y.iloc[rest].to_numpy(), pred, rng


@demo("ppi-breast-cancer", "Uncertainty (gap #9)", "AI labels + a few human labels = a valid estimate (PPI)", ["sklearn: breast_cancer"],
      "Goal: the share of malignant tumours in 489 cases. An AI labeler (~85-90% accurate) labels all of them; a human "
      "checks only 60. Compare: AI-only (biased, no honest CI), human-only (honest but wide), PPI (honest and narrower). "
      "The true share is shown so you can see which intervals contain it.")
def ppi_breast_cancer(seed: int = 0):
    truth, ai, rng = _weak_labeler(seed)
    audited = rng.choice(len(truth), 60, replace=False)
    rest = np.setdiff1d(np.arange(len(truth)), audited)
    iv = tf.ppi_mean(truth[audited], ai[audited], ai[rest])
    human_only = iv.details["labels_only"]
    text = (
        f"True malignant share:           {truth.mean():.3f}\n"
        f"AI labels only:                 {ai.mean():.3f}  (no valid interval; AI accuracy {np.mean(ai == truth):.1%})\n"
        f"60 human labels only:           {human_only}\n"
        f"Prediction-powered (PPI++):     {iv}\n"
        f"The AI labels were worth about {iv.details['effective_labeled_n']:.0f} human labels."
    )
    return text, {"truth": truth.mean(), "ai_only": ai.mean(), "human_only": list(human_only), "ppi": list(iv),
                  "effective_labeled_n": iv.details["effective_labeled_n"]}


@demo("labeler-breast-cancer", "Uncertainty (gap #9)", "How good is the AI labeler? (audit sample)", ["sklearn: breast_cancer"],
      "Accuracy with a confidence interval, Cohen's kappa, per-class recall, and whether the AI over- or under-labels malignant cases.")
def labeler_breast_cancer(seed: int = 0):
    truth, ai, rng = _weak_labeler(seed)
    sample = rng.choice(len(truth), 100, replace=False)
    names = np.array(["benign", "malignant"])
    rep = tf.labeler_report(names[truth[sample]], names[ai[sample]])
    return str(rep), {"accuracy": list(rep.accuracy), "kappa": rep.kappa}


@demo("conformal-diabetes", "Uncertainty (gap #9)", "Prediction intervals with guaranteed coverage (conformal)", ["sklearn: diabetes"],
      "A linear model predicts disease progression. Conformal intervals promise at least 90% coverage on average over random splits. "
      "One split with ~110 test patients can land a few points either side; the average over 200 random splits should be ~90% or a bit above.")
def conformal_diabetes(seed: int = 0):
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import LinearRegression

    X, y = load_diabetes(return_X_y=True)

    def one_split(rng):
        idx = rng.permutation(len(y))
        tr, cal, te = idx[:220], idx[220:330], idx[330:]
        model = LinearRegression().fit(X[tr], y[tr])
        lo, hi = tf.conformal_regression(y[cal], model.predict(X[cal]), model.predict(X[te]), alpha=0.1)
        return float(np.mean((y[te] >= lo) & (y[te] <= hi))), float((hi - lo).mean() / 2)

    rng = np.random.default_rng(seed)
    cover, half = one_split(rng)
    many = np.array([one_split(rng)[0] for _ in range(200)])
    text = (f"Target coverage: at least 90%\n"
            f"This split ({len(y) - 330} held-out patients): {cover:.1%}, interval +/-{half:.1f} (outcome ranges {y.min():.0f}-{y.max():.0f})\n"
            f"Average over 200 random splits: {many.mean():.1%} (5th-95th percentile {np.quantile(many, 0.05):.1%} to {np.quantile(many, 0.95):.1%})")
    return text, {"coverage": cover, "half_width": half, "average_coverage_200_splits": float(many.mean())}


# =========================================================================== 10. reports


def build_report() -> tf.Report:
    """A report assembled from real results above."""
    nw = northwind_revenue()
    exp = tf.explain_change(nw, "revenue", by=["shipCountry", "employee"], period_col="quarter", before="1997Q1", after="1998Q1")
    did_df = load("organ_donations")
    did_df["treated"] = (did_df["State"] == "California").astype(int)
    did_df["post"] = (did_df["Quarter_Num"] >= 4).astype(int)
    did = tf.diff_in_diff(did_df, "Rate", treated="treated", post="post", unit="State", time="Quarter_Num")
    top = exp.top(1).iloc[0]

    r = tf.Report("trustframe playground report")
    r.add("rev_before", exp.before_value, fmt="money", source="Northwind order lines, 1997Q1")
    r.add("rev_after", exp.after_value, fmt="money", source="Northwind order lines, 1998Q1")
    r.add("rev_growth", exp.pct_change, fmt="pct")
    r.add("top_segment", f"{top['dimension']} = {top['segment']}")
    r.add("top_contribution", top["contribution"], fmt="money")
    r.add("did_effect", did.estimate, fmt="pp", ci=did.ci,
          caveat="Assumes California would otherwise have followed the other states' trend (pre-trend test passed).",
          source="diff-in-diff, 27 states, clustered by state")
    r.section("Sales")
    r.write("Revenue grew from {rev_before} to {rev_after} ({rev_growth}). The largest single driver was {top_segment}, "
            "adding {top_contribution}.")
    r.write("Segments were ranked by their exact contribution to the change in total revenue.", detail=True)
    r.section("Policy")
    r.write("California's new organ-donor form changed its registration rate by {did_effect|ci} relative to other states.")
    return r


LLM_SUMMARY = ("Northwind revenue jumped from $138k to $298k (+116%), led by USA. "
               "California's new form cut donor registrations by 2.2 points, roughly a 9% relative drop.")
