from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "dashboard" / "app.py")
CONTINUOUS = [
    "poverty_income_ratio",
    "bmi",
    "waist_cm",
    "sbp",
    "dbp",
    "hba1c",
    "total_chol",
    "hdl",
    "creatinine",
]
BINARY = [
    "current_smoker",
    "diabetes",
    "hypertension_dx",
    "bp_medication",
    "cholesterol_medication",
]


@pytest.fixture
def cohort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame(
        {
            "patient_id": [str(i) for i in range(n)],
            "cycle": 2013,
            "age": rng.uniform(40, 79, n).round(0),
            "sex": rng.choice(["F", "M"], n),
            **{c: rng.normal(100, 10, n) for c in CONTINUOUS},
            **{c: rng.integers(0, 2, n).astype(float) for c in BINARY},
            "race_white": 1.0,
            "cvd_death_5y": [1] * 20 + [0] * (n - 20),
        }
    )
    df["days_to_event"] = np.where(df["cvd_death_5y"] == 1, rng.integers(30, 1800, n), np.nan)
    path = tmp_path / "cohort.parquet"
    df.to_parquet(path)
    monkeypatch.setenv("APP_COHORT_PATH", str(path))
    return path


def test_cohort_page_renders(cohort: Path) -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()

    assert not at.exception
    assert at.metric[0].value == "80"
    assert at.metric[1].value == "20"


def _model_page_script() -> None:
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("app", os.environ["DASHBOARD_APP"])
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.make_model_page(app.CONFIGS["cv_death_5y"])()


def test_model_page_renders(cohort: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nhanes_cv_risk.config import ExperimentConfig
    from nhanes_cv_risk.models.train_prediction import train

    params = {
        "n_estimators": 10,
        "max_depth": 2,
        "calibration": "sigmoid",
        "conformal_alpha": 0.1,
        "n_bootstrap": 20,
    }
    train(ExperimentConfig("t", cohort, "cvd_death_5y", 0, params), tmp_path / "results")
    monkeypatch.setenv("APP_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DASHBOARD_APP", APP)

    at = AppTest.from_function(_model_page_script, default_timeout=60).run()

    assert not at.exception
    assert "AUROC (test)" in [m.label for m in at.metric]
