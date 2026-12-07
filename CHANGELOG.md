# Changelog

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
