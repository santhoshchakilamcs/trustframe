# Changelog

## 0.2.4 (2026-12-14)

### Fixed
- `verify_text` (regression in 0.2.3): a direction word adds change facts to the facts a clause names instead of
  replacing them, so the level next to a change keeps its metric. "Revenue grew 12% to $1.23M", "Revenue rose 12%,
  reaching $1,234,567", "Revenue dropped 8% to 900" and "Churn fell from 7% to 5%" pass again. A change fact is tried
  first only for a number written as a percentage or points, and an unqualified `growth` attaches only when the clause
  names the only level metric among the facts, so "Churn rose 12%" no longer borrows revenue's growth.
- `audit` traces `df.loc[mask]` and `df.loc[mask, cols]` like `df[mask]`: an empty `.loc` filter is logged, with the
  case/whitespace hint.

## 0.2.3 (2026-12-14)

### Fixed
- `explain_series`: a first or last period with under 20% of the median period's rows is marked incomplete and kept out
  of every comparison, so one stray ride on the day before the data starts no longer turns -5.7% into +11.2% with four
  false "drops". A near-zero baseline no longer scales seasonal expectations into the millions.
- `verify_text`: when several facts are named, only the best match counts (most of its own words in the clause), and a
  word every fact shares names none of them, so "Male survival was 74%" no longer passes on female survival's 74.2%.
  Two-letter name words ("eu", "us") count.
- `verify_text`: a direction word lets a number match a change fact (growth, change, delta, pct, yoy) about the named
  metric, so "Revenue grew 12%" passes against `growth = 0.12`; a positive change no longer supports "fell 12%".
- `scan`: zeros are flagged when they sit clearly apart from the other values, whatever their count (20 zero diamond
  depths), and a few values over 3x the next largest are flagged as extreme (y = 58.9 when the rest stop at 10.5).
- `scan` leakage: a text value whose rows all share one outcome is reported even when the column's score is under the
  cutoff (cash rides: 0% tipped across 1,812 rows).
- `audit`: a boolean filter such as `df[df.col == "yes"]` that returns no rows now suggests the value with other case or
  spaces, as `query()` did.
- `scan` is quieter: zero notes on the same rows of several columns are one line, a text-number column gets one issue
  instead of a type and a placeholder issue, constant columns share one line, rows identical apart from their ID that all
  sit at a column's most common value are LOW and called likely real, several equally strong predictors of a numeric
  target are LOW leakage, and rating-scale detection needs levels starting at 0 or 1 (diabetes `s4` is not a scale).

### Added
- `JoinCheck.summary()`, and `e_value` returns a named `EValue(point, ci)` that still unpacks as a pair.
- Docs: `verify_text` says derived numbers ("4 times as likely") need their own facts; `check_parity` explains that
  pandas `groupby` drops missing keys by default while Polars and SQL keep them.
- Tests for each of these against public datasets (taxis, diamonds, Telco churn, scikit-learn's breast cancer and
  diabetes), downloaded once and skipped when offline.

## 0.2.2 (2026-12-14)

### Fixed
- `verify_text` no longer passes a number with the wrong sign or for the wrong metric. Direction words decide the sign ("grew 12%" fails against -12%, "fell 12%" passes), a number only matches a fact named in the words around it ("churn hit 12%" cannot borrow growth's 12%), and a match that holds only at one significant figure ("$1M" for 1.23M) is reported separately as approximate. Each miss says why.
- Part vs. whole check: no minimum row count, so a 3-row summary table is checked too; when only one or two rows break the rule they are listed, and numbers print as 15,115,761 instead of 1.51158e+07.
- Unit-change check compares an amount with a count that tracks it. If revenue per unit jumps 100x it is a likely unit change (HIGH); if both jump together and the ratio stays level it says either volume really changed or both switched units (MEDIUM). Code columns with 12 or fewer whole values (months, ratings) are skipped.
- `placebo_test(..., time_col=)` shuffles the treatment only within time blocks, so a treatment that lines up with a trend no longer passes. Without `time_col` the summary says shuffling ignores time.
- `estimate_effect` warns when treatment lines up with time (AUC of date, or time blocks explaining 80% of who was treated); uses `time_col=` or the frame's only datetime column.
- Leakage: a yes/no target needs AUC 0.99 (was 0.97) for HIGH on the score alone, so strong real predictors such as tenure for churn show as MEDIUM. Numeric (Spearman) and multiclass cutoffs are unchanged; the docs say the check scores one column at a time.
- `scan` no longer raises `TypeError: unhashable type` on a column of lists or dicts, and reports duplicate column
  names as a `duplicate_columns` issue instead of raising `AttributeError` while checking the frame.
- `explain_change` / `explain_series` keep a real category named `(missing)` separate from the group of null values;
  the two used to merge into one segment with a total that matched neither.
- `verify_text` no longer counts the parts of dates and times (`2024-11-15`, `15/11/2024`, `10:30`) as unsupported
  numbers.
- `cohen_kappa` drops items that lack a label from either side instead of scoring them as disagreements.
  `labeler_report` skips items with no reference label, and reports items the labeler left unlabelled as
  abstentions (`n_abstained`) with `accuracy_with_abstentions`, which counts them as wrong, so skipping hard
  items cannot inflate accuracy.
- Clear errors for invalid `proportion_ci` success counts, non-positive margins in the sample-size helpers,
  `bootstrap_ci(n_resamples=0)`, and a tuple of observations passed to `bootstrap_ci`.
- A single bare column name (`by="region"`, `confounders="age"`, `checks="missing"`, `id_columns="id"`) is accepted
  wherever a list of names is expected.

### Added
- `compare_models(y, pred_a, pred_b, metric)`: paired bootstrap of the metric difference, with a winner only when the interval excludes 0.
- `check_rules(df, {condition: requirement})`: user-declared rules run as pandas expressions; reports rows matched, broken and skipped for missing values, and flags rules that matched nothing.
- `check_coverage(y, lower, upper, target=)`: the coverage intervals actually achieved once outcomes arrive, and whether misses are one-sided. The `conformal_regression` docs now say that no warning does not mean the coverage holds.
- `trustframe scan` takes `--checks` (a comma-separated subset of the checks) and `--id-columns` (columns that
  identify rows, instead of detecting them). A missing or unreadable file now prints a message and exits 2
  instead of a traceback.

## 0.2.1 (2026-12-14)

### New
- **Part vs. whole check** in `scan` (`part_exceeds_whole`): flags rows where a completed, cancelled, refunded, net or
  other subset amount is larger than the total it belongs to. Columns are paired by name (`Cancelled_Units` with
  `Total_Preorder_Units`, `net_revenue` with `gross_revenue`); rates, averages, targets and limits are never paired.
- **Proportional drivers** in `explain_change` and `explain_series`: each segment's share of the change is compared with
  its share of the volume.
  - When every segment moved in proportion to its size, the summary says the change is broad-based instead of naming
    the biggest segment as the driver.
  - Drill-downs skip dimensions that moved evenly.
  - New `ChangeExplanation.broad_based` and `.standout()`; segment tables gain `share_of_volume` and `excess`; events
    gain `broad_based`.
- **`conformal_regression`** warns (`TrustWarning`) when its coverage guarantee is unlikely to hold: test predictions
  outside the calibration range, or calibration errors drifting across the set. New `relative=True` scales intervals
  with the prediction, for errors that grow with the level.

### Fixes
- `fractional_scale` / `synthetic_rows` no longer fire on multipliers (1 and 1.12), percentages that happen to hit
  whole numbers, coded midpoints or 0/1 flags. A scale now needs at least three consecutive whole-number levels with
  nearly every value inside them. On 56 public datasets this removed 19 false alarms and kept every real one.
- `placeholder` no longer flags a code such as 99 that sits right next to the real values (a 20-98 range). It must be
  clearly apart from them, or negative in a column that is otherwise never negative.

## 0.2.0 (2026-12-07)

### New
- **`explain_series`** finds the unusual changes in a metric over time on its own and explains each one by segment:
  - Spikes and dips: one period, then back to normal.
  - Jumps and drops: lasting step changes.
  - Rises and declines: gradual changes over several periods.
- Seasonality: with dated data and two full cycles of history, each change is compared with the same change a season earlier, scaled for growth. The segment breakdown explains only the unusual part.
- Partial periods: a first or last period that the data covers only partly is marked and never reported as a drop.
- `SeriesExplanation`:
  - `.event(period)` gives the full breakdown of one change.
  - `.plot()` draws the series with expected values and flagged changes.
  - `.values` has per-period scores.
- The default `threshold=3.5` was chosen by simulation. On three years of monthly data with no real change, about 1 run in 20 reports anything. A planted 8% drop in one segment is found about 94% of the time.

### Fixes
- `explain_change` summaries printed the "other segments moved the opposite way" amount with the wrong sign.

### Website
- The website moved to https://trustframelib.site.

## 0.1.1 (2026-12-05)

### Fixes
- `proportion_ci` returns exact 0 and 1 bounds when no trials or all trials succeed.

### Packaging
- PyPI links to the repository and issue tracker.
- The source distribution is trimmed.
- Releases are published through trusted publishing.

## 0.1.0 (2026-12-05)

First release with seven modules: `trace` (`audit`), `quality` (`scan`), `explain`, `causal`, `parity`, `uncertainty` and `report`.
