import json
from pathlib import Path

import numpy as np
import pandas as pd

from nhanes_cv_risk.config import ExperimentConfig
from nhanes_cv_risk.models.train_prediction import feature_matrix, train


def _cohort(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hba1c = rng.normal(5.9, 0.3, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(hba1c - 6.2) * 6))).astype(int)
    return pd.DataFrame(
        {
            "patient_id": [f"P{i}" for i in range(n)],
            "index_date": pd.Timestamp("2018-01-01"),
            "age": rng.uniform(20, 80, n),
            "sex": rng.choice(["F", "M"], n),
            "hba1c": np.where(rng.random(n) < 0.1, np.nan, hba1c),
            "obesity": rng.integers(0, 2, n),
            "t2d_5y": y,
            "days_to_t2d": np.where(y == 1, 500.0, np.nan),
        }
    )


def test_feature_matrix_drops_ids_and_target_and_encodes_sex() -> None:
    x = feature_matrix(_cohort(10), "t2d_5y")

    assert list(x.columns) == ["age", "sex_male", "hba1c", "obesity"]


def test_train_writes_all_artifacts_with_sane_metrics(tmp_path: Path) -> None:
    data = tmp_path / "cohort.parquet"
    _cohort().to_parquet(data)
    cfg = ExperimentConfig(
        name="t",
        data_path=data,
        target="t2d_5y",
        seed=0,
        params={
            "n_estimators": 30,
            "max_depth": 2,
            "calibration": "sigmoid",
            "conformal_alpha": 0.1,
            "n_bootstrap": 50,
        },
    )

    metrics = train(cfg, tmp_path / "out")

    for f in [
        "metrics.json",
        "test_predictions.parquet",
        "roc.parquet",
        "calibration.parquet",
        "shap_global.parquet",
        "shap_test.parquet",
    ]:
        assert (tmp_path / "out" / f).exists()
    assert metrics["auroc"] > 0.6  # signal planted through hba1c
    assert json.loads((tmp_path / "out" / "metrics.json").read_text())["n_test"] == 80
    top = pd.read_parquet(tmp_path / "out" / "shap_global.parquet").iloc[0]["feature"]
    assert top == "hba1c"
