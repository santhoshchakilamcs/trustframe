"""Causal effect estimates with their assumptions and robustness checks attached.

Most business questions are causal ("did the campaign *cause* more purchases?").
This module gives you a guarded path from data to an answer:

* :func:`estimate_effect` - effect of a binary treatment adjusting for confounders,
  with four estimators side by side (naive, regression, IPW, doubly robust),
  covariate balance, overlap diagnostics and an E-value for sensitivity.
* :func:`diff_in_diff` - difference-in-differences for a before/after change
  that hit one group, with an optional parallel-trends pre-test.
* :func:`placebo_test` - shuffle the treatment and check the effect disappears.

Every result's ``summary()`` states the assumptions in plain language.
Only NumPy and pandas are needed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ._util import as_list, fmt_num, fmt_p, p_two_sided, z_value

__all__ = [
    "estimate_effect",
    "diff_in_diff",
    "placebo_test",
    "CausalEstimate",
    "DiDResult",
    "PlaceboResult",
    "e_value",
    "EValue",
]


# --------------------------------------------------------------------------- linear algebra


def _ols(y: np.ndarray, X: np.ndarray, cluster: Optional[np.ndarray] = None):
    """OLS with heteroskedasticity-robust (HC1) or cluster-robust standard errors."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    n, k = X.shape
    Xe = X * e[:, None]
    if cluster is None:
        meat = Xe.T @ Xe
        adj = n / max(n - k, 1)
    else:
        codes = pd.factorize(cluster)[0]
        G = int(codes.max()) + 1
        S = np.zeros((G, k))
        np.add.at(S, codes, Xe)
        meat = S.T @ S
        adj = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = adj * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.clip(np.diag(cov), 0, None))


def _logit_fit(Z: np.ndarray, t: np.ndarray, ridge: float = 1e-4, iters: int = 100) -> np.ndarray:
    beta = np.zeros(Z.shape[1])
    I = np.eye(Z.shape[1])
    I[0, 0] = 0.0  # do not penalize the intercept
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
        W = p * (1 - p)
        H = Z.T @ (Z * W[:, None]) + ridge * len(t) * I
        g = Z.T @ (t - p) - ridge * len(t) * (I @ beta)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(H) @ g
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))


def _binary(s: pd.Series, name: str) -> np.ndarray:
    vals = pd.unique(s.dropna())
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype=float)
    if len(vals) != 2:
        raise ValueError(f"{name!r} must have exactly two values, found {len(vals)}")
    if set(vals) <= {0, 1}:
        return s.to_numpy(dtype=float)
    hi = sorted(vals, key=str)[1]
    return (s == hi).to_numpy(dtype=float)


def _design(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame(index=df.index)
    X = pd.get_dummies(df[list(cols)], drop_first=True, dtype=float).astype(float)
    return X.loc[:, X.std(ddof=0) > 0]


def _standardize(X: np.ndarray) -> np.ndarray:
    if X.shape[1] == 0:
        return X
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    return (X - X.mean(axis=0)) / sd


class EValue(NamedTuple):
    """Result of :func:`e_value`. Unpacks like the old ``(e_point, e_ci)`` tuple."""

    point: float
    ci: float


def e_value(estimate: float, outcome_sd: float, ci: Optional[tuple] = None) -> EValue:
    """VanderWeele-Ding E-value for a difference in means, via the standardized-effect approximation.

    Returns ``EValue(point, ci)``, which also unpacks as ``e_point, e_ci``: how strongly (as a risk ratio) an unmeasured confounder
    would need to be tied to both treatment and outcome to explain away the estimate
    (or move the confidence interval to include zero).
    """

    def ev(d):
        rr = math.exp(0.91 * abs(d))
        return rr + math.sqrt(rr * (rr - 1))

    if not outcome_sd or not math.isfinite(outcome_sd):
        return EValue(float("nan"), float("nan"))
    point = ev(estimate / outcome_sd)
    if ci is None:
        return EValue(point, float("nan"))
    lo, hi = ci
    if lo <= 0 <= hi:
        return EValue(point, 1.0)
    return EValue(point, ev(min(abs(lo), abs(hi)) / outcome_sd))


# --------------------------------------------------------------------------- estimate_effect


@dataclass
class CausalEstimate:
    treatment: str
    outcome: str
    confounders: list
    estimate: float
    se: float
    ci: tuple
    p_value: float
    method: str
    n: int
    n_treated: int
    estimates: pd.DataFrame
    balance: pd.DataFrame
    e_value: float
    e_value_ci: float
    confidence: float = 0.95
    warnings: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)

    def summary(self) -> str:
        lo, hi = self.ci
        lines = [
            f"Effect of {self.treatment!r} on {self.outcome!r}: {fmt_num(self.estimate, signed=True)} "
            f"({self.confidence:.0%} CI {fmt_num(lo)} to {fmt_num(hi)}, {fmt_p(self.p_value)}; {self.method}, "
            f"n={self.n:,}, treated={self.n_treated:,})",
        ]
        naive = self.estimates.set_index("method").loc["naive difference", "estimate"]
        if self.confounders:
            lines.append(
                f"Without adjustment the difference is {fmt_num(naive, signed=True)}; adjusting for "
                f"{len(self.confounders)} confounder(s) moves it to {fmt_num(self.estimate, signed=True)}."
            )
        lines.append("Estimators:")
        for _, r in self.estimates.iterrows():
            lines.append(f"  {r['method']:<22} {fmt_num(r['estimate'], signed=True):>10}  [{fmt_num(r['ci_low'])}, {fmt_num(r['ci_high'])}]")
        if math.isfinite(self.e_value):
            lines.append(
                f"Sensitivity: an unmeasured confounder would need a risk-ratio association of {self.e_value:.2f} with both "
                f"treatment and outcome to explain the estimate away ({self.e_value_ci:.2f} to make the CI include 0)."
            )
        if self.warnings:
            lines.append("Warnings:")
            lines += [f"  ! {w}" for w in self.warnings]
        lines.append("This is causal only if:")
        lines += [f"  - {a}" for a in self.assumptions]
        return "\n".join(lines)

    __str__ = summary


def _row(method, est, se, z):
    return {
        "method": method,
        "estimate": est,
        "se": se,
        "ci_low": est - z * se,
        "ci_high": est + z * se,
        "p_value": p_two_sided(est / se) if se > 0 else float("nan"),
    }


def _smd(x: np.ndarray, t: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    w = np.ones_like(x) if w is None else w
    m1 = np.average(x[t == 1], weights=w[t == 1])
    m0 = np.average(x[t == 0], weights=w[t == 0])
    v1 = np.average((x[t == 1] - m1) ** 2, weights=w[t == 1])
    v0 = np.average((x[t == 0] - m0) ** 2, weights=w[t == 0])
    sd = math.sqrt((v1 + v0) / 2)
    return (m1 - m0) / sd if sd > 0 else 0.0


def estimate_effect(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: Sequence[str] = (),
    *,
    confidence: float = 0.95,
    trim: float = 0.01,
    time_col: Optional[str] = None,
) -> CausalEstimate:
    """Average effect of a binary ``treatment`` on ``outcome``, adjusting for ``confounders``.

    Reports a doubly robust (AIPW) estimate as the headline, alongside the naive
    difference, regression adjustment and inverse-propensity weighting so you can
    see whether they agree. Categorical confounders are one-hot encoded; rows with
    missing values in any used column are dropped (and counted in the warnings).

    ``time_col`` (or, if not given, the frame's only datetime column) is used to warn
    when treatment is concentrated in one stretch of time: then anything else that
    changed over that time can pass for the effect. Pair it with
    ``placebo_test(..., time_col=...)``.
    """
    confounders = as_list(confounders)
    cols = [treatment, outcome, *confounders]
    tc = time_col if time_col is not None else _only_datetime(df)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found: {missing}")
    data = df[cols].dropna()
    dropped = len(df) - len(data)
    t = _binary(data[treatment], treatment)
    y = data[outcome].to_numpy(dtype=float)
    n, n1 = len(y), int(t.sum())
    if n1 < 2 or n - n1 < 2:
        raise ValueError("need at least two treated and two untreated rows")
    Xc_df = _design(data, confounders)
    Xc = Xc_df.to_numpy(dtype=float)
    z = z_value(confidence)
    ones = np.ones((n, 1))
    warns = []
    if dropped:
        warns.append(f"{dropped:,} rows dropped for missing values in {cols}")
    if tc is not None and tc in df.columns:
        w = _timing_warning(df.loc[data.index, tc], t)
        if w:
            warns.append(w)

    # naive
    y1, y0 = y[t == 1], y[t == 0]
    naive = y1.mean() - y0.mean()
    naive_se = math.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    rows = [_row("naive difference", naive, naive_se, z)]

    # regression adjustment
    beta, se = _ols(y, np.column_stack([ones, t, Xc]))
    rows.append(_row("regression adjustment", beta[1], se[1], z))

    # propensity scores
    Z = np.column_stack([ones, _standardize(Xc)])
    e_raw = _logit_fit(Z, t) if Xc.shape[1] else np.full(n, t.mean())
    e = np.clip(e_raw, trim, 1 - trim)

    # IPW (Hajek) with influence-function SE (treats propensities as known: slightly conservative)
    w1, w0 = t / e, (1 - t) / (1 - e)
    m1, m0 = (w1 * y).sum() / w1.sum(), (w0 * y).sum() / w0.sum()
    ipw = m1 - m0
    psi_ipw = w1 * (y - m1) / w1.mean() - w0 * (y - m0) / w0.mean()
    rows.append(_row("inverse propensity", ipw, psi_ipw.std(ddof=1) / math.sqrt(n), z))

    # AIPW (doubly robust)
    Xo = np.column_stack([ones, Xc])
    b1, _ = _ols(y[t == 1], Xo[t == 1])
    b0, _ = _ols(y[t == 0], Xo[t == 0])
    mu1, mu0 = Xo @ b1, Xo @ b0
    psi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    aipw, aipw_se = psi.mean(), psi.std(ddof=1) / math.sqrt(n)
    rows.append(_row("doubly robust (AIPW)", aipw, aipw_se, z))
    est_df = pd.DataFrame(rows)

    # balance
    weights = t / e + (1 - t) / (1 - e)
    bal = [
        {"covariate": c, "smd_raw": _smd(Xc[:, j], t), "smd_weighted": _smd(Xc[:, j], t, weights)}
        for j, c in enumerate(Xc_df.columns)
    ]
    bal_df = pd.DataFrame(bal, columns=["covariate", "smd_raw", "smd_weighted"])
    bad = bal_df[bal_df["smd_weighted"].abs() > 0.1]
    if len(bad):
        warns.append(f"covariates still imbalanced after weighting (|SMD|>0.1): {list(bad['covariate'])[:6]}")

    # overlap (common support): units whose propensity lies outside the other group's range have no comparable counterpart
    if Xc.shape[1]:
        lo = max(e_raw[t == 1].min(), e_raw[t == 0].min())
        hi = min(e_raw[t == 1].max(), e_raw[t == 0].max())
        if hi < lo:
            warns.append("treated and untreated propensity ranges do not overlap at all; there is no comparable control for anyone")
        else:
            outside = float(((e_raw < lo) | (e_raw > hi)).mean())
            if outside > 0.1:
                warns.append(
                    f"{outside:.0%} of rows have a propensity outside the range shared by both groups (weak overlap); "
                    "estimates for them lean on extrapolation"
                )
        extreme_w = float(np.max(weights) / np.sum(weights))
        if extreme_w > 0.05:
            warns.append(f"one unit carries {extreme_w:.0%} of the total IPW weight; weighted estimates are fragile")

    adj = est_df[est_df["method"] != "naive difference"]["estimate"].to_numpy()
    if confounders and (np.ptp(adj) > 2 * aipw_se or len(set(np.sign(adj))) > 1):
        warns.append("adjusted estimators disagree by more than 2 standard errors; model specification matters here")

    ci = (aipw - z * aipw_se, aipw + z * aipw_se)
    ev, ev_ci = e_value(aipw, float(y0.std(ddof=1)), ci)
    assumptions = [
        f"no unmeasured confounding: {confounders or 'nothing'} capture every common cause of {treatment!r} and {outcome!r}",
        "confounders were measured before treatment and are not affected by it",
        "overlap: every kind of unit could have received either treatment",
        "one unit's treatment does not affect another unit's outcome (no interference)",
    ]
    return CausalEstimate(
        treatment=treatment,
        outcome=outcome,
        confounders=confounders,
        estimate=float(aipw),
        se=float(aipw_se),
        ci=(float(ci[0]), float(ci[1])),
        p_value=p_two_sided(aipw / aipw_se) if aipw_se > 0 else float("nan"),
        method="doubly robust (AIPW)",
        n=n,
        n_treated=n1,
        estimates=est_df,
        balance=bal_df,
        e_value=ev,
        e_value_ci=ev_ci,
        confidence=confidence,
        warnings=warns,
        assumptions=assumptions,
    )


# --------------------------------------------------------------------------- difference in differences


@dataclass
class DiDResult:
    outcome: str
    estimate: float
    se: float
    ci: tuple
    p_value: float
    means: pd.DataFrame
    pretrend: Optional[dict]
    n: int
    confidence: float = 0.95
    warnings: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)

    def summary(self) -> str:
        lo, hi = self.ci
        lines = [
            f"Difference-in-differences effect on {self.outcome!r}: {fmt_num(self.estimate, signed=True)} "
            f"({self.confidence:.0%} CI {fmt_num(lo)} to {fmt_num(hi)}, {fmt_p(self.p_value)}, n={self.n:,})",
            "Group means:",
        ]
        for idx, r in self.means.iterrows():
            lines.append(f"  {idx:<10} before {fmt_num(r['before']):>10}  after {fmt_num(r['after']):>10}  change {fmt_num(r['change'], signed=True):>10}")
        if self.pretrend:
            pt = self.pretrend
            lines.append(
                f"Pre-period trend difference (treated - control per time unit): {fmt_num(pt['slope_difference'], signed=True)} "
                f"({fmt_p(pt['p_value'])})"
            )
        if self.warnings:
            lines += [f"  ! {w}" for w in self.warnings]
        lines.append("This is causal only if:")
        lines += [f"  - {a}" for a in self.assumptions]
        return "\n".join(lines)

    __str__ = summary


def _numeric_time(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(s):
        return ((s - s.min()).dt.total_seconds() / 86400.0).to_numpy(dtype=float)
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=float)
    order = {v: i for i, v in enumerate(sorted(pd.unique(s), key=str))}
    return s.map(order).to_numpy(dtype=float)


def diff_in_diff(
    df: pd.DataFrame,
    outcome: str,
    treated: str,
    post: str,
    *,
    unit: Optional[str] = None,
    time: Optional[str] = None,
    covariates: Sequence[str] = (),
    confidence: float = 0.95,
) -> DiDResult:
    """Difference-in-differences: ``(treated after - treated before) - (control after - control before)``.

    ``treated`` and ``post`` are two-valued columns. Pass ``unit`` to cluster
    standard errors by unit (recommended for panel data) and ``time`` to test
    whether the groups were already trending apart before the change.
    """
    covariates = as_list(covariates)
    cols = [outcome, treated, post, *covariates] + [c for c in (unit, time) if c]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found: {missing}")
    data = df[list(dict.fromkeys(cols))].dropna()
    y = data[outcome].to_numpy(dtype=float)
    g = _binary(data[treated], treated)
    p = _binary(data[post], post)
    Xc = _design(data, covariates).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(y)), g, p, g * p, Xc])
    cl = data[unit].to_numpy() if unit else None
    beta, se = _ols(y, X, cl)
    z = z_value(confidence)
    est, s = float(beta[3]), float(se[3])
    warns = []
    cells = pd.DataFrame({"g": g, "p": p, "y": y}).groupby(["g", "p"])["y"].mean()
    if len(cells) < 4:
        raise ValueError("need rows in all four treated/post cells")
    means = pd.DataFrame(
        {"before": [cells[(1.0, 0.0)], cells[(0.0, 0.0)]], "after": [cells[(1.0, 1.0)], cells[(0.0, 1.0)]]},
        index=["treated", "control"],
    )
    means["change"] = means["after"] - means["before"]

    pretrend = None
    if time:
        pre = data[p == 0]
        if pre[time].nunique() >= 3:
            tn = _numeric_time(pre[time])
            gp = _binary(pre[treated], treated)
            Xp = np.column_stack([np.ones(len(tn)), gp, tn, gp * tn])
            bp, sp = _ols(pre[outcome].to_numpy(dtype=float), Xp, pre[unit].to_numpy() if unit else None)
            pv = p_two_sided(bp[3] / sp[3]) if sp[3] > 0 else float("nan")
            pretrend = {"slope_difference": float(bp[3]), "se": float(sp[3]), "p_value": pv}
            if pv < 0.05:
                warns.append(
                    "groups were already trending apart before the change (p<0.05); the parallel-trends assumption looks doubtful"
                )
        else:
            warns.append("need at least 3 pre-period time points to test parallel trends")
    if unit is None:
        warns.append("standard errors are not clustered; pass unit= for repeated observations of the same units")
    return DiDResult(
        outcome=outcome,
        estimate=est,
        se=s,
        ci=(est - z * s, est + z * s),
        p_value=p_two_sided(est / s) if s > 0 else float("nan"),
        means=means,
        pretrend=pretrend,
        n=len(y),
        confidence=confidence,
        warnings=warns,
        assumptions=[
            "parallel trends: without the change, treated and control would have moved by the same amount",
            "the change did not alter who is in each group (no composition shift)",
            "nothing else that affects the outcome changed for only one group at the same time",
            "the control group was not affected by the change (no spillover)",
        ],
    )


# --------------------------------------------------------------------------- placebo


@dataclass
class PlaceboResult:
    actual: float
    placebo_effects: np.ndarray
    p_value: float
    kind: str = "shuffled"  # "shuffled" labels, or shuffled "within time blocks"

    def summary(self) -> str:
        q = np.quantile(np.abs(self.placebo_effects), 0.95)
        what = "same-timing placebo" if self.kind == "within time blocks" else "shuffled-treatment"
        verdict = (
            f"the real effect stands out from {what} noise"
            if self.p_value < 0.05
            else f"the real effect is NOT distinguishable from {what} noise"
            + ("; when the treatment's timing alone gives effects this large, time trends could explain it"
               if self.kind == "within time blocks" else "")
        )
        out = (
            f"Placebo test ({self.kind}): actual effect {fmt_num(self.actual, signed=True)}; 95% of {len(self.placebo_effects)} placebo "
            f"effects are within +/-{fmt_num(q)} (permutation {fmt_p(self.p_value)}); {verdict}."
        )
        if self.kind == "shuffled":
            out += (" Shuffling ignores time: if treatment lines up with a period, pass time_col= to shuffle within"
                    " time blocks instead.")
        return out

    __str__ = summary


def placebo_test(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: Sequence[str] = (),
    *,
    n_permutations: int = 500,
    seed: Optional[int] = 0,
    time_col: Optional[str] = None,
    n_blocks: int = 20,
) -> PlaceboResult:
    """Re-estimate the effect (regression adjustment) on many fake treatments.

    Without ``time_col`` the treatment labels are shuffled at random. That only asks
    whether the effect beats noise: it cannot notice that treatment lines up with a
    stretch of time, and then it passes exactly when the causal claim is weakest.

    With ``time_col`` the labels are shuffled only within ``n_blocks`` equal-size
    stretches of time. Each placebo then has the real treatment's share in every
    stretch, so it lines up with time trends exactly as much as the real one. If those
    placebos show effects as large as the real one, timing alone could explain it;
    when treatment was randomized within dates, the real effect still stands out.
    """
    confounders = as_list(confounders)
    cols = [treatment, outcome, *confounders] + ([time_col] if time_col and time_col not in confounders else [])
    data = df[cols].dropna()
    if time_col:
        data = data.sort_values(time_col, kind="mergesort")
    t = _binary(data[treatment], treatment)
    y = data[outcome].to_numpy(dtype=float)
    Xc = _design(data, confounders).to_numpy(dtype=float)
    ones = np.ones((len(y), 1))

    def coef(tt):
        X = np.column_stack([ones, tt, Xc])
        return float((np.linalg.pinv(X) @ y)[1])

    actual = coef(t)
    rng = np.random.default_rng(seed)
    if time_col:
        # Shuffle only within time blocks: every placebo keeps the real treatment's share in each stretch of
        # time, so a trend that lines up with the treatment shows up in the placebos too.
        n = len(t)
        q = max(2, min(n_blocks, n // 10))
        tm = pd.to_datetime(data[time_col], errors="coerce") if not _is_num(data[time_col]) else data[time_col]
        blocks = pd.qcut(pd.Series(tm.to_numpy()).rank(method="first"), q, labels=False).to_numpy()
        groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]

        def within(tt):
            out = tt.copy()
            for g in groups:
                out[g] = tt[rng.permutation(g)]
            return out

        placebo = np.array([coef(within(t)) for _ in range(n_permutations)])
        kind = "within time blocks"
    else:
        placebo = np.array([coef(rng.permutation(t)) for _ in range(n_permutations)])
        kind = "shuffled"
    p = (1 + np.sum(np.abs(placebo) >= abs(actual))) / (n_permutations + 1)
    return PlaceboResult(actual, placebo, float(p), kind)


def _is_num(x: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)


def _only_datetime(df: pd.DataFrame) -> Optional[str]:
    cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    return cols[0] if len(cols) == 1 else None


def _timing_warning(when: pd.Series, t: np.ndarray) -> Optional[str]:
    """Warn when time alone separates treated from untreated rows."""
    w = pd.to_datetime(when, errors="coerce")
    ok = w.notna().to_numpy()
    if ok.sum() < 10 or w[ok].nunique() < 3:
        return None
    x = w[ok].astype("int64").to_numpy(dtype=float)
    tt = t[ok]
    if tt.min() == tt.max():
        return None
    from ._util import auc_score

    a = auc_score(x, tt)
    sep = max(a, 1 - a)
    # AUC sees only "treated later" or "treated earlier". A treatment switched off for a middle stretch is
    # caught by how much of who-was-treated twenty equal time blocks explain on their own (eta squared).
    blocks = pd.qcut(pd.Series(x).rank(method="first"), min(20, max(2, len(x) // 10)), labels=False).to_numpy()
    means = pd.Series(tt).groupby(blocks).transform("mean").to_numpy()
    eta2 = float(np.var(means) / np.var(tt)) if np.var(tt) > 0 else 0.0
    if sep < 0.8 and eta2 < 0.8:
        return None
    t1 = w[ok][tt == 1]
    span = f"{t1.quantile(0.1):%Y-%m-%d} to {t1.quantile(0.9):%Y-%m-%d}"
    return (
        f"treatment lines up with time: date alone separates treated from untreated rows (AUC {sep:.2f}, time blocks explain {eta2:.0%}; most treated "
        f"rows fall {span}), so anything else that changed then can pass for the effect. Run "
        "placebo_test(..., time_col=...) and consider a design that compares within the same dates"
    )
