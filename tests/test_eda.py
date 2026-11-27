import numpy as np
import pandas as pd
import pytest

from nhanes_cv_risk.eda import cumulative_incidence, prevalence_by_group, table_one


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "outcome": [0, 0, 1, 1],
            "age": [40.0, 60.0, 50.0, np.nan],
            "obesity": [0, 1, 1, 1],
            "days_to_t2d": [np.nan, np.nan, 100.0, 400.0],
        }
    )


def test_table_one_reports_mean_sd_counts_and_missing(df: pd.DataFrame) -> None:
    t1 = table_one(df, "outcome", continuous=["age"], binary=["obesity"]).set_index("variable")

    assert t1.loc["age", "0"] == "50.0 (14.1)"
    assert t1.loc["age", "missing_%"] == 25.0
    assert t1.loc["obesity", "1"] == "2 (100.0%)"


def test_cumulative_incidence_reaches_event_share(df: pd.DataFrame) -> None:
    ci = cumulative_incidence(df, "outcome", "days_to_t2d", horizon_days=450, step=150)

    assert ci["cumulative_incidence"].tolist() == [0.0, 0.25, 0.25, 0.5]
    assert ci["cumulative_incidence"].is_monotonic_increasing


def test_prevalence_by_group_is_long_format(df: pd.DataFrame) -> None:
    prev = prevalence_by_group(df, "outcome", ["obesity"])

    assert set(prev.columns) == {"outcome", "condition", "prevalence"}
    assert prev.set_index("outcome").loc[1, "prevalence"] == 1.0
