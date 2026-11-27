"""Building blocks for target trial emulation with point treatments.

- Propensity scores (logistic regression on standardised, median-imputed covariates).
- Inverse probability of treatment weights (stabilised, optionally truncated) and overlap weights.
- Standardised mean differences (covariate balance), weighted or not.
- Weighted Aalen-Johansen cumulative incidence in the presence of competing risks.
- E-value for sensitivity to unmeasured confounding (VanderWeele & Ding, 2017).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def prepare_covariates(df: pd.DataFrame, covariates: list[str]) -> pd.DataFrame:
    """Median-impute and add missingness indicators so no participant is dropped."""
    x = df[covariates].astype(float).copy()
    for col in covariates:
        if x[col].isna().any():
            x[f"{col}_missing"] = x[col].isna().astype(float)
            x[col] = x[col].fillna(x[col].median())
    return x


def propensity_scores(x: pd.DataFrame, treated: np.ndarray, seed: int = 0) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    model.fit(x, treated)
    return model.predict_proba(x)[:, 1]


def iptw_weights(
    ps: np.ndarray, treated: np.ndarray, stabilized: bool = True, truncate: float | None = None
) -> np.ndarray:
    """ATE weights. Stabilised: P(T=t) / P(T=t | X). Truncation at the given upper percentile."""
    treated = np.asarray(treated, dtype=int)
    p_t = treated.mean() if stabilized else 1.0
    p_c = (1 - treated.mean()) if stabilized else 1.0
    w = np.where(treated == 1, p_t / ps, p_c / (1 - ps))
    if truncate is not None:
        w = np.minimum(w, np.percentile(w, truncate))
    return w


def overlap_weights(ps: np.ndarray, treated: np.ndarray) -> np.ndarray:
    """ATO weights: emphasise participants with clinical equipoise; bounded, exact mean balance
    on the propensity-model covariates (Li, Morgan & Zaslavsky, 2018)."""
    treated = np.asarray(treated, dtype=int)
    return np.where(treated == 1, 1 - ps, ps)


def standardized_mean_differences(
    x: pd.DataFrame, treated: np.ndarray, weights: np.ndarray | None = None
) -> pd.Series:
    treated = np.asarray(treated, dtype=int)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    out = {}
    for col in x.columns:
        v = x[col].to_numpy(dtype=float)
        m1 = np.average(v[treated == 1], weights=w[treated == 1])
        m0 = np.average(v[treated == 0], weights=w[treated == 0])
        # pooled SD from the unweighted sample keeps the denominator fixed across weightings
        s = np.sqrt((v[treated == 1].var(ddof=1) + v[treated == 0].var(ddof=1)) / 2)
        out[col] = 0.0 if s == 0 else (m1 - m0) / s
    return pd.Series(out)


def weighted_cumulative_incidence(
    time: np.ndarray,
    cause: np.ndarray,
    event_of_interest: int,
    weights: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Weighted Aalen-Johansen estimator.

    `cause` is 0 for censored, otherwise the cause code of the first event. Returns the cumulative
    incidence of `event_of_interest` evaluated at each time in `grid`.
    """
    time = np.asarray(time, dtype=float)
    cause = np.asarray(cause, dtype=int)
    w = np.asarray(weights, dtype=float)
    event_times = np.unique(time[cause > 0])
    surv, cif, curve_t, curve_v = 1.0, 0.0, [0.0], [0.0]
    for t in event_times:
        at_risk = w[time >= t].sum()
        if at_risk <= 0:
            break
        d_any = w[(time == t) & (cause > 0)].sum()
        d_k = w[(time == t) & (cause == event_of_interest)].sum()
        cif += surv * d_k / at_risk
        surv *= 1 - d_any / at_risk
        curve_t.append(t)
        curve_v.append(cif)
    idx = np.searchsorted(np.asarray(curve_t), np.asarray(grid, dtype=float), side="right") - 1
    return np.asarray(curve_v)[idx]


def e_value(rr: float, ci_limit: float | None = None) -> tuple[float, float | None]:
    """E-value for a risk ratio and for the CI limit closest to the null."""

    def _ev(r: float) -> float:
        r = 1 / r if r < 1 else r
        return r + np.sqrt(r * (r - 1))

    point = _ev(rr)
    if ci_limit is None:
        return point, None
    crosses_null = (rr < 1 <= ci_limit) or (rr > 1 >= ci_limit)
    return point, 1.0 if crosses_null else _ev(ci_limit)
