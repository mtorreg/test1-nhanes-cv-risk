import numpy as np
import pandas as pd
import pytest

from nhanes_cv_risk.causal.estimators import (
    e_value,
    iptw_weights,
    overlap_weights,
    prepare_covariates,
    propensity_scores,
    standardized_mean_differences,
    weighted_cumulative_incidence,
)


def _confounded(n: int = 20000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Sicker people (high z) are treated more AND die more; treatment truly lowers risk by 5 pp."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    treated = (rng.random(n) < 1 / (1 + np.exp(-1.5 * z))).astype(int)
    p_outcome = np.clip(0.15 + 0.08 * z - 0.05 * treated, 0.01, 0.99)
    y = (rng.random(n) < p_outcome).astype(int)
    return pd.DataFrame({"z": z}), treated, y


def test_iptw_removes_confounding_by_indication() -> None:
    x, t, y = _confounded()
    ps = propensity_scores(x, t)
    w = iptw_weights(ps, t)

    crude = y[t == 1].mean() - y[t == 0].mean()
    adjusted = np.average(y[t == 1], weights=w[t == 1]) - np.average(y[t == 0], weights=w[t == 0])

    assert crude > 0  # treated look harmful before adjustment
    assert adjusted == pytest.approx(-0.05, abs=0.015)


def test_weighting_balances_the_confounder() -> None:
    x, t, _ = _confounded()
    ps = propensity_scores(x, t)

    before = abs(standardized_mean_differences(x, t)["z"])
    after_iptw = abs(standardized_mean_differences(x, t, iptw_weights(ps, t))["z"])
    after_ow = abs(standardized_mean_differences(x, t, overlap_weights(ps, t))["z"])

    assert before > 0.5
    assert after_iptw < 0.05
    assert after_ow < 0.01  # overlap weights balance means (almost) exactly


def test_prepare_covariates_imputes_and_flags_missing() -> None:
    x = prepare_covariates(
        pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]}), ["a", "b"]
    )

    assert x["a"].tolist() == [1.0, 2.0, 3.0]
    assert x["a_missing"].tolist() == [0.0, 1.0, 0.0]
    assert "b_missing" not in x


def test_cumulative_incidence_without_censoring_equals_proportion() -> None:
    time = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    cause = np.array([1, 2, 1, 0, 0, 0, 0, 0, 0, 0])  # 0 here = still alive at end of follow-up
    time[cause == 0] = 10

    cif = weighted_cumulative_incidence(time, cause, 1, np.ones(10), np.array([0, 2, 5, 10]))

    assert cif.tolist() == pytest.approx([0.0, 0.1, 0.2, 0.2])  # competing death not counted


def test_cumulative_incidence_handles_censoring() -> None:
    # 4 people: one censored at t=1, then two events among the 3 remaining at risk
    time = np.array([1.0, 2.0, 3.0, 4.0])
    cause = np.array([0, 1, 1, 0])

    cif = weighted_cumulative_incidence(time, cause, 1, np.ones(4), np.array([3.0]))

    assert cif[0] == pytest.approx(1 / 3 + (2 / 3) * (1 / 2))


def test_e_value_known_values() -> None:
    point, ci = e_value(0.5, 0.8)

    assert point == pytest.approx(2 + np.sqrt(2))  # RR 0.5 -> 1/0.5 = 2 -> E = 3.41
    assert ci == pytest.approx(1.25 + np.sqrt(1.25 * 0.25))
    assert e_value(0.8, 1.1)[1] == 1.0  # CI crosses the null
