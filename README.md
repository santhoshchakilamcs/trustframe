# trustframe

[![PyPI](https://img.shields.io/pypi/v/trustframe?color=34d399)](https://pypi.org/project/trustframe/)
[![Python](https://img.shields.io/pypi/pyversions/trustframe)](https://pypi.org/project/trustframe/)
[![Downloads](https://static.pepy.tech/badge/trustframe)](https://pepy.tech/project/trustframe)
[![Tests](https://github.com/santhoshchakilamcs/trustframe/actions/workflows/tests.yml/badge.svg)](https://github.com/santhoshchakilamcs/trustframe/actions/workflows/tests.yml)
[![License](https://img.shields.io/github/license/santhoshchakilamcs/trustframe)](https://github.com/santhoshchakilamcs/trustframe/blob/main/LICENSE)

**[Website](https://trustframelib.site/)** · **[PyPI](https://pypi.org/project/trustframe/)** · **[Changelog](https://github.com/santhoshchakilamcs/trustframe/blob/main/CHANGELOG.md)** · **[Contributing](https://github.com/santhoshchakilamcs/trustframe/blob/main/CONTRIBUTING.md)** · **[Report an issue](https://github.com/santhoshchakilamcs/trustframe/issues)**

**Trustworthy data analysis for pandas.** Libraries such as pandas, Polars and scikit-learn make computing easy. trustframe helps with what they leave to you: knowing whether the result is *right*.

```bash
pip install trustframe              # numpy + pandas only
pip install "trustframe[all]"       # + polars, duckdb, matplotlib, pyarrow
```

| Module | The gap it fills | Main entry points |
|---|---|---|
| `trace` | Silent pandas bugs: fan-out joins, lossy `dropna`, filters that match nothing | `audit()`, `check_join()` |
| `quality` | Problems you didn't write a rule for: target leakage, `-999`/`"N/A"` placeholders, unit changes, hidden duplicates | `scan()` |
| `explain` | "Revenue dropped 8%, why?", and "what changed, and when?" across a whole time series | `explain_change()`, `explain_series()` |
| `causal` | Causal effects with their assumptions and robustness checks attached | `estimate_effect()`, `diff_in_diff()`, `placebo_test()` |
| `parity` | Same analysis, different backend, different answer? | `compare()`, `check_parity()` |
| `uncertainty` | Error bars by default; valid inference from LLM labels | `bootstrap_ci()`, `ppi_mean()`, `conformal_*()`, `sample_size_*()` |
| `report` | Reports where every number is computed, verified and keeps its caveats | `Report`, `verify_text()`, `lint_chart()` |

```python
import trustframe as tf
```

## Who it's for

* **Data scientists** who build models and want to know the score will hold up: leakage, synthetic rows, honest intervals.
* **Data and BI analysts** who explain why a metric moved and need the numbers in a deck to be right.
* **Analytics engineers** whose pipelines join, filter and dedupe tables, and who want silent row loss caught.
* **ML engineers** comparing pandas, Polars and SQL versions of the same logic.
* **Researchers and students** who need causal estimates with their assumptions and sensitivity spelled out.
* **Anyone reviewing an AI-written analysis**: `verify_text` checks every number against what was actually computed.


---

## 1. Catch silent pandas bugs: `audit`

```python
with tf.audit() as log:
    df = orders.merge(customer_tags, on="customer_id")
    df = df.dropna()
    active = df.query("status == 'Active'")

print(log)
```
```
AuditLog: 3 operations, 3 warnings
!!   1. merge                10,000 ->     34,512 @ analysis.py:12
         ! join increased rows from 10,000 to 34,512 (x3.45); 2,871 key value(s) are duplicated in the
           right table, so sums over left-table columns will be double-counted
!!   2. dropna               34,512 ->     19,880 @ analysis.py:13
         ! dropna removed 14,632 rows (42%); column 'coupon' alone has 14,600 nulls (consider subset=)
!!   3. query                19,880 ->          0 @ analysis.py:14
         ! filter returned 0 rows for "status == 'Active'"; 'status' contains 'active' (case/whitespace differs)
```

It traces `merge`, `join`, `dropna`, `drop_duplicates`, `query`, boolean filtering and `concat`. Suspicious steps raise a `TrustWarning`, or a `TrustError` with `audit(strict=True)`, which works well for checking LLM-generated pipelines. `@tf.audited` is the decorator form. Before joining, `tf.check_join(left, right, on="id")` reports the relationship (1:1, 1:many, ...), match rates and expected row counts.

## 2. Find what your validation rules miss: `scan`

```python
report = tf.scan(df, target="churned", time_col="signup_date")
print(report)
```
```
QualityReport: 600 rows x 7 columns, 4 issue(s) (2 high, 1 medium, 1 low)
  HIGH   leakage      [cancel_date] whether 'cancel_date' is missing almost determines 'churned' (AUC 1.00);
                      the field is probably filled in only after the outcome
  HIGH   unit_change  [monthly_spend] typical magnitude jumps about x91 around 2022-10-28 and stays there;
                      a unit change (dollars->cents, seconds->ms, thousands->units) or a real change in level.
                      No count column to compare against; check which
  MEDIUM placeholder  [tenure] value -999 appears 30 times (5.0%) outside the range of every other value [1, 59]
  LOW    id_column    [customer_id] looks like an identifier; exclude it from model features
```

Checks include leakage (by value and by missingness), placeholder numbers, strings and dates, numbers stored as text, unit changes over time, parts larger than their totals (cancelled > total orders), synthetic in-between values on rating scales, exact duplicates, duplicates hidden by an ID column or by case/whitespace, heavy missingness and constant columns. From the shell:

```bash
trustframe scan data.csv --target churned --time signup_date --fail-on high
trustframe scan data.csv --checks leakage,placeholder --id-columns order_id  # narrow it
```

Exits 0 when clean, 1 when `--fail-on` is reached, 2 when the file or an argument is unusable.

## 3. Explain why a metric changed: `explain_change`

```python
exp = tf.explain_change(sales, "revenue", by=["region", "channel", "product"],
                        period_col="quarter", before="Q2", after="Q3")
print(exp)
exp.top(10)          # ranked segments across all dimensions
```
```
revenue went from 600 to 550 (-50, -8.3%).
Largest driver: region = EU, contributing -60 (120.0% of the change).
Partly offset by region = APAC (+10).
Drill-down: region=EU -> channel=paid accounts for -60 (120.0% of the total change).
```

Sums and counts are split exactly. For averages and ratios (`agg="mean"`, or `metric=("orders", "sessions")` for a conversion rate) each segment's contribution is split into a **rate effect** (the segment changed) and a **mix effect** (its share of volume changed).

### Every change over time: `explain_series`

`explain_change` compares two periods you pick. `explain_series` walks the whole series, finds the unusual changes itself and explains each one:

```python
r = tf.explain_series(sales, "revenue", by=["region", "channel"], time_col="date")
print(r)
r.event("2025-03")   # full breakdown of one change
r.plot()             # the series with expected values and flagged changes
```
```
revenue over 36 periods (2023-01 to 2025-12): 7.55k -> 8.65k (+1.09k, +14.5%, comparing the first and last 12 periods).
  Main driver overall: channel = organic (+876).
2 unusual change(s), compared with the same change one season (12 periods) earlier:
  2024-07  spike      950 vs expected 690 (+260); driven by region=APAC (+253, 97.3%)
  2025-03  drop       839 vs expected 932 (-93.4); driven by channel=paid / region=EU (-73, 78.1%)
```

* **Kinds of change:** one-period spikes and dips (they go back), lasting jumps and drops (they stay), and gradual rises and declines (a climb over several periods that no single step reveals).
* **Seasonality:** with monthly, quarterly, weekly or daily dates and two full cycles of history, each change is compared with the same change a season earlier, scaled for growth, so "Q3 always dips" is not flagged and the breakdown explains only the unusual part. Without seasonality, a steady trend is not flagged but a break in it is.
* **Partial periods:** a first or last period the data covers only partly (an export taken mid-month) is marked and never reported as a drop.
* **Few false alarms:** the default `threshold=3.5` was chosen by simulation: on three years of monthly data with no real change, about 1 run in 20 reports anything. Lower it to find more.

## 4. Causal effects with assumptions attached: `causal`

```python
res = tf.estimate_effect(df, treatment="got_email", outcome="spend", confounders=["age", "segment", "tenure"])
print(res)
```
```
Effect of 'got_email' on 'spend': +1.94 (95% CI 1.76 to 2.13, p<0.001; doubly robust (AIPW), n=3,000, treated=1,484)
Without adjustment the difference is +4.68; adjusting for 3 confounder(s) moves it to +1.94.
Estimators:
  naive difference            +4.68  [4.44, 4.91]
  regression adjustment       +1.94  [1.78, 2.11]
  inverse propensity          +1.89  [1.5, 2.27]
  doubly robust (AIPW)        +1.94  [1.76, 2.13]
Sensitivity: an unmeasured confounder would need a risk-ratio association of 2.81 with both treatment
and outcome to explain the estimate away (2.63 to make the CI include 0).
This is causal only if:
  - no unmeasured confounding: [...] capture every common cause of 'got_email' and 'spend'
  ...
```

It also reports covariate balance, overlap problems and disagreement between estimators. `tf.diff_in_diff(df, "y", treated="group", post="after_launch", unit="store", time="week")` adds clustered errors and a parallel-trends pre-test. `tf.placebo_test(..., time_col="date")` re-estimates with the treatment shuffled within time blocks, so a treatment that lines up with a trend cannot pass.

## 5. Same answer on every backend: `parity`

```python
import polars as pl
res = tf.check_parity(df, {
    "pandas": lambda d: d.groupby("region", as_index=False)["revenue"].sum(),
    "polars": ("polars", lambda d: d.group_by("region").agg(pl.col("revenue").sum())),
    "duckdb": "SELECT region, SUM(revenue) AS revenue FROM df GROUP BY region",
}, keys=["region"])
res.assert_all_equal()
```

`tf.compare(a, b, keys=...)` diffs any two tables (pandas, Polars, Arrow, DuckDB). It tolerates float noise and row order, treats all null flavours as equal, and points out an empty string compared against a null.

## 6. Uncertainty by default: `uncertainty`

```python
tf.bootstrap_ci(x, np.median)                       # any statistic
tf.metric_ci(y_true, y_pred, "auc")                 # model metrics
tf.compare_models(y, pred_a, pred_b, "mae")         # is A really better than B? (paired)
tf.check_coverage(y, lower, upper, target=0.9)      # coverage you actually got
tf.proportion_ci(17, 120)                           # Wilson interval

# 50,000 items labelled by an LLM, 300 also labelled by humans:
iv = tf.ppi_mean(human_labels, llm_labels_on_those_300, llm_labels_on_the_rest)
print(iv)                                           # valid CI even though the LLM is biased
iv.details["effective_labeled_n"]                   # what the LLM labels were worth in human labels

tf.labeler_report(human, llm)                       # accuracy CI, kappa, per-class recall, label-rate shift
lo, hi = tf.conformal_regression(y_cal, pred_cal, pred_test, alpha=0.1)   # 90% coverage, any model
tf.sample_size_ab(p_baseline=0.10, mde=0.02)        # users per arm
```

## 7. Reports whose numbers are verified: `report`

```python
r = tf.Report("Q3 revenue review")
r.add("revenue", 1_234_567, fmt="money", source="warehouse.revenue_q3")
r.add("growth", -0.12, fmt="pct", ci=(-0.15, -0.09), caveat="Pending refunds are excluded")
r.add("conversion", tf.proportion_ci(312, 10_000), fmt="pct")
r.write("Revenue was {revenue}, a change of {growth|ci}. Conversion held at {conversion}.")
r.write("Intervals are bootstrap over orders.", detail=True)      # analyst-only
r.save("q3.html", audience="exec")

# Check an LLM-written summary against the facts:
print(r.verify("Revenue hit $1.2M, down 12%, while churn rose to 7.5%."))
```
```
3 number(s) checked: 2 supported, 1 unsupported
  ok '$1.2M' = revenue
  ok '12%' = growth
  !! '7.5%' (no matching fact)
```

`tf.lint_chart(fig)` flags bar axes that don't start at zero, pies with too many slices, crowded line charts, missing labels and legends, and dual y-axes.

---

Requires Python 3.9+, NumPy and pandas. MIT licensed.

## Try it

This repository also has two hands-on ways to explore the library. Neither is part of the PyPI package.

* **`playground/`**: a FastAPI web app with demos on public datasets (Titanic, penguins, telco churn, Northwind, Gapminder,
  LaLonde, organ donations), plus an upload page that runs every tool on your own CSV. Start it with `bash playground/run.sh`.
  The datasets are downloaded from their public sources on first use.
* **`notebooks/obesity_with_trustframe.ipynb`**: a step-by-step walkthrough on the UCI obesity dataset. It finds that about 75% of
  rows are synthetic, that the target leaks through BMI, and that model accuracy falls from 93% to 61% on real-looking rows.
  Open it with `bash notebooks/open.sh` (after running the playground once to create its environment).

## Development

```bash
pip install -e ".[all]" pytest
pytest
```

## Contributing

Questions, bug reports and ideas are welcome: [open an issue](https://github.com/santhoshchakilamcs/trustframe/issues).
Pull requests too; see [CONTRIBUTING.md](https://github.com/santhoshchakilamcs/trustframe/blob/main/CONTRIBUTING.md) for how to set up, test and submit a change.
