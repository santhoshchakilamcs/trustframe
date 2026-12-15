"""trustframe: trustworthy data analysis.

Modules map to the gaps that dataframe libraries leave open:

* :mod:`trustframe.trace`       - catch silent pandas bugs (fan-out joins, lossy dropna, empty filters)
* :mod:`trustframe.quality`     - find leakage, placeholders, unit changes and hidden duplicates
* :mod:`trustframe.explain`     - explain why a metric changed (root-cause / contribution analysis)
* :mod:`trustframe.causal`      - causal effects with assumptions and robustness checks attached
* :mod:`trustframe.parity`      - check results agree across pandas, Polars, DuckDB, ...
* :mod:`trustframe.uncertainty` - intervals, LLM-label inference (PPI), conformal sets, sample sizes
* :mod:`trustframe.report`      - reports whose numbers are computed and verified
"""
from .causal import CausalEstimate, DiDResult, EValue, PlaceboResult, diff_in_diff, e_value, estimate_effect, placebo_test
from .explain import ChangeExplanation, SeriesExplanation, explain_change, explain_series
from .parity import ParityReport, ParityResults, check_parity, compare, sql, to_pandas
from .quality import Issue, QualityReport, RuleReport, check_rules, scan
from .report import Fact, Report, UnknownFactError, VerificationResult, lint_chart, verify_text
from .trace import AuditLog, JoinCheck, Thresholds, TrustError, TrustWarning, audit, audited, check_join
from .uncertainty import (
    Interval,
    bootstrap_ci,
    check_coverage,
    cohen_kappa,
    compare_models,
    conformal_classification,
    conformal_regression,
    fleiss_kappa,
    labeler_report,
    mean_ci,
    ModelComparison,
    metric_ci,
    minimum_detectable_effect,
    ppi_mean,
    proportion_ci,
    sample_size_ab,
    sample_size_mean,
    sample_size_proportion,
)

__version__ = "0.2.3"

__all__ = [
    "audit", "audited", "check_join", "AuditLog", "JoinCheck", "Thresholds", "TrustWarning", "TrustError",
    "scan", "QualityReport", "Issue", "check_rules", "RuleReport",
    "explain_change", "ChangeExplanation", "explain_series", "SeriesExplanation",
    "estimate_effect", "diff_in_diff", "placebo_test", "e_value", "EValue", "CausalEstimate", "DiDResult", "PlaceboResult",
    "compare", "check_parity", "sql", "to_pandas", "ParityReport", "ParityResults",
    "Interval", "bootstrap_ci", "mean_ci", "proportion_ci", "metric_ci", "compare_models", "ModelComparison", "ppi_mean", "cohen_kappa", "fleiss_kappa",
    "labeler_report", "conformal_regression", "conformal_classification", "check_coverage", "sample_size_proportion",
    "sample_size_mean", "sample_size_ab", "minimum_detectable_effect",
    "Report", "Fact", "verify_text", "VerificationResult", "lint_chart", "UnknownFactError",
    "__version__",
]
