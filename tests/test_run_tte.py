from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from nhanes_cv_risk.causal.run_tte import run
from nhanes_cv_risk.config import ExperimentConfig

APP = str(Path(__file__).parents[1] / "dashboard" / "app.py")


def _cohort(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Older people are advised/treated more and die more; treatment halves CVD hazard."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(40, 79, n)
    treated = (rng.random(n) < 1 / (1 + np.exp(-(age - 55) / 6))).astype(float)
    hazard = 0.0004 * np.exp((age - 60) / 10) * np.where(treated == 1, 0.5, 1.0)
    t_cvd = rng.exponential(1 / hazard)
    t_other = rng.exponential(1 / 0.0008, n)
    follow = np.full(n, 120.0)
    time = np.minimum.reduce([t_cvd, t_other, follow])
    died = time < follow
    ucod = np.where(died & (t_cvd <= t_other), 1, np.where(died, 2, np.nan))
    return pd.DataFrame(
        {
            "age": age,
            "sex": rng.choice(["F", "M"], n),
            "cholesterol_med_advised": 1.0,
            "cholesterol_medication": treated,
            "any_death": died.astype(int),
            "ucod": ucod,
            "months_followup": np.ceil(time),
        }
    )


@pytest.fixture
def results(tmp_path: Path) -> Path:
    data = tmp_path / "cohort.parquet"
    _cohort().to_parquet(data)
    cfg = ExperimentConfig(
        name="t",
        data_path=data,
        target="cvd_death",
        seed=0,
        params={
            "eligibility": "cholesterol_med_advised",
            "treatment": "cholesterol_medication",
            "horizon_months": 120,
            "cvd_causes": [1],
            "negative_control_cause": 4,
            "confounders": ["age", "sex_male"],
            "truncate_percentile": 99,
            "n_bootstrap": 30,
        },
    )
    out = tmp_path / "causal"
    run(cfg, out)
    return out


def test_tte_corrects_confounding_by_indication(results: Path) -> None:
    import json

    s = json.loads((results / "summary.json").read_text())

    assert s["estimates"]["crude"]["risk_ratio"] > s["estimates"]["iptw"]["risk_ratio"]
    assert s["estimates"]["iptw"]["risk_ratio"] < 0.8  # true effect is protective (HR 0.5)
    assert s["cox_iptw_hr"] == pytest.approx(0.5, abs=0.2)
    for f in ["balance.parquet", "propensity.parquet", "curves.parquet"]:
        assert (results / f).exists()


def _causal_page_script() -> None:
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("app", os.environ["DASHBOARD_APP"])
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.make_causal_page(app.CAUSAL_CFG)()


def test_causal_page_renders(results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_CAUSAL_DIR", str(results))
    monkeypatch.setenv("DASHBOARD_APP", APP)

    at = AppTest.from_function(_causal_page_script, default_timeout=120).run()

    assert not at.exception
    assert "Eligible (advised treatment)" in [m.label for m in at.metric]
