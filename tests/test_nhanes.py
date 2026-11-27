import numpy as np
import pandas as pd
import pytest

from nhanes_cv_risk.cohorts.nhanes import derive_features

COHORT = {"horizon_months": 60, "cvd_causes": [1, 5]}


def _raw(**overrides) -> pd.DataFrame:
    row = {
        "SEQN": 1.0,
        "cycle": 2013,
        "RIDAGEYR": 60.0,
        "RIAGENDR": 1.0,
        "RIDRETH1": 3.0,
        "INDFMPIR": 2.5,
        "BMXBMI": 28.0,
        "BMXWAIST": 100.0,
        "BPXSY1": 130.0,
        "BPXSY2": 140.0,
        "BPXSY3": 0.0,  # 0 = not measured
        "BPXDI1": 80.0,
        "BPXDI2": 90.0,
        "LBXGH": 5.9,
        "LBXTC": 200.0,
        "LBDHDD": 50.0,
        "LBXSCR": 1.0,
        "SMQ020": 1.0,
        "SMQ040": 1.0,
        "DIQ010": 2.0,
        "BPQ020": 1.0,
        "BPQ050A": 1.0,
        "BPQ080": 1.0,
        "BPQ090D": 1.0,
        "BPQ100D": np.nan,
        "MCQ160B": 2.0,
        "MCQ160C": 2.0,
        "MCQ160E": 2.0,
        "MCQ160F": 2.0,
        "ELIGSTAT": 1.0,
        "MORTSTAT": 0.0,
        "UCOD_LEADING": np.nan,
        "PERMTH_EXM": 70.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_blood_pressure_ignores_zero_readings() -> None:
    df = derive_features(_raw(), COHORT)

    assert df.loc[0, "sbp"] == pytest.approx(135.0)
    assert df.loc[0, "dbp"] == pytest.approx(85.0)


def test_questionnaire_coding() -> None:
    df = derive_features(_raw(), COHORT)

    assert df.loc[0, "current_smoker"] == 1.0
    assert df.loc[0, "diabetes"] == 0.0
    assert df.loc[0, "cholesterol_medication"] == 0.0  # asked (BPQ080) but no "yes"
    assert df.loc[0, "race_white"] == 1.0


@pytest.mark.parametrize(
    ("mortstat", "ucod", "months", "expected"),
    [
        (1.0, 1.0, 30.0, 1),  # heart disease death within 5 years
        (1.0, 5.0, 59.0, 1),  # cerebrovascular death within 5 years
        (1.0, 1.0, 80.0, 0),  # cardiovascular death after the horizon
        (1.0, 2.0, 30.0, 0),  # cancer death: competing event, not an outcome
        (0.0, np.nan, 70.0, 0),  # alive
    ],
)
def test_outcome_is_cardiovascular_death_within_horizon(mortstat, ucod, months, expected) -> None:
    raw = _raw(MORTSTAT=mortstat, UCOD_LEADING=ucod, PERMTH_EXM=months)

    assert derive_features(raw, COHORT).loc[0, "cvd_death_5y"] == expected


def test_cholesterol_advice_and_negative_control() -> None:
    advised = derive_features(_raw(BPQ090D=1.0), COHORT).loc[0, "cholesterol_med_advised"]
    never_told = derive_features(_raw(BPQ080=2.0), COHORT).loc[0, "cholesterol_med_advised"]
    accident = derive_features(_raw(MORTSTAT=1.0, UCOD_LEADING=4.0, PERMTH_EXM=20.0), COHORT)

    assert advised == 1.0
    assert never_told == 0.0  # never told high cholesterol, so never advised
    assert accident.loc[0, "accident_death_5y"] == 1
    assert accident.loc[0, "cvd_death_5y"] == 0
