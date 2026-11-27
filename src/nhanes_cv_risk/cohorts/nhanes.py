"""NHANES (real, public) cardiovascular mortality cohort with linked mortality to 2019.

Design (one row per participant):
- NHANES 2005-2014 examined adults aged 40-79, eligible for mortality linkage.
- Primary prevention: no self-reported coronary disease, heart attack, stroke or heart failure.
- Outcome: death from heart disease or cerebrovascular disease within 60 months of the exam.
  Deaths from other causes are competing events and stay as non-events.
- Survey weights are not used: the goal is individual risk prediction, not national estimates.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# NCHS public-use linked mortality file layout (1-based columns)
MORTALITY_COLSPECS = {
    "SEQN": (1, 6),
    "ELIGSTAT": (15, 15),
    "MORTSTAT": (16, 16),
    "UCOD_LEADING": (17, 19),
    "PERMTH_EXM": (46, 48),
}

RACE = {1: "mexican_american", 2: "other_hispanic", 3: "white", 4: "black", 5: "other"}


def download(params: dict[str, Any]) -> Path:
    import truststore

    truststore.inject_into_ssl()  # use the OS trust store (works behind corporate proxies)
    raw = Path(params["raw_dir"])
    for year, suffix in params["cycles"].items():
        cycle_dir = raw / year
        cycle_dir.mkdir(parents=True, exist_ok=True)
        for component in params["components"]:
            target = cycle_dir / f"{component}_{suffix}.xpt"
            if not target.exists():
                url = params["data_url"].format(year=year, component=component, suffix=suffix)
                urllib.request.urlretrieve(url, target)
        mort = cycle_dir / "mortality.dat"
        if not mort.exists():
            url = params["mortality_url"].format(year=year, end=int(year) + 1)
            urllib.request.urlretrieve(url, mort)
    return raw


def read_mortality(path: Path) -> pd.DataFrame:
    colspecs = [(a - 1, b) for a, b in MORTALITY_COLSPECS.values()]
    df = pd.read_fwf(path, colspecs=colspecs, names=list(MORTALITY_COLSPECS), dtype=str)
    return df.apply(pd.to_numeric, errors="coerce")


def read_cycle(cycle_dir: Path, suffix: str, components: list[str]) -> pd.DataFrame:
    merged = None
    for component in components:
        df = pd.read_sas(cycle_dir / f"{component}_{suffix}.xpt", format="xport", encoding="infer")
        merged = df if merged is None else merged.merge(df, on="SEQN", how="left")
    merged = merged.merge(read_mortality(cycle_dir / "mortality.dat"), on="SEQN", how="left")
    merged["cycle"] = int(cycle_dir.name)
    return merged


def _yes(series: pd.Series) -> pd.Series:
    """NHANES questionnaire coding: 1 = yes, 2 = no, 7/9 = refused/don't know (-> missing)."""
    return series.map({1.0: 1.0, 2.0: 0.0})


def derive_features(raw: pd.DataFrame, cohort: dict[str, Any]) -> pd.DataFrame:
    sbp = raw.filter(regex=r"^BPXSY[1-4]$").replace(0, np.nan).mean(axis=1)
    dbp = raw.filter(regex=r"^BPXDI[1-4]$").replace(0, np.nan).mean(axis=1)
    smoked_100 = _yes(raw["SMQ020"])
    current = raw["SMQ040"].isin([1.0, 2.0]).astype(float).where(smoked_100.notna())
    prior_cvd = pd.concat(
        [_yes(raw[c]) for c in ["MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"]], axis=1
    ).max(axis=1)

    df = pd.DataFrame(
        {
            "patient_id": raw["SEQN"].astype(int).astype(str),
            "cycle": raw["cycle"],
            "age": raw["RIDAGEYR"],
            "sex": raw["RIAGENDR"].map({1.0: "M", 2.0: "F"}),
            "poverty_income_ratio": raw["INDFMPIR"],
            "bmi": raw["BMXBMI"],
            "waist_cm": raw["BMXWAIST"],
            "sbp": sbp,
            "dbp": dbp,
            "hba1c": raw["LBXGH"],
            "total_chol": raw["LBXTC"],
            "hdl": raw["LBDHDD"],
            "creatinine": raw["LBXSCR"],
            "current_smoker": np.where(smoked_100 == 0, 0.0, current),
            "diabetes": _yes(raw["DIQ010"]),
            "hypertension_dx": _yes(raw["BPQ020"]),
            "bp_medication": _yes(raw["BPQ050A"]).fillna(0).where(raw["BPQ020"].notna()),
            "cholesterol_medication": _yes(raw["BPQ100D"]).fillna(0).where(raw["BPQ080"].notna()),
            # Doctor advised cholesterol medication (asked only if told high cholesterol)
            "cholesterol_med_advised": np.where(raw["BPQ080"] == 2, 0.0, _yes(raw["BPQ090D"])),
            "prior_cvd": prior_cvd,
            "eligible": raw["ELIGSTAT"] == 1,
            "mortstat": raw["MORTSTAT"],
            "ucod": raw["UCOD_LEADING"],
            "months_followup": raw["PERMTH_EXM"],
        }
    )
    for code, name in RACE.items():
        df[f"race_{name}"] = (raw["RIDRETH1"] == code).astype(float)

    horizon = int(cohort["horizon_months"])
    cvd_death = (df["mortstat"] == 1) & df["ucod"].isin(cohort["cvd_causes"])
    df["cvd_death_5y"] = (cvd_death & (df["months_followup"] <= horizon)).astype(int)
    df["days_to_event"] = np.where(cvd_death, df["months_followup"] * 30.44, np.nan)
    # Negative control outcome for causal analyses: accidental death (UCOD_LEADING 004)
    accident = (df["mortstat"] == 1) & (df["ucod"] == 4)
    df["accident_death_5y"] = (accident & (df["months_followup"] <= horizon)).astype(int)
    df["any_death"] = (df["mortstat"] == 1).astype(int)
    return df


def build_cohort(raw_dir: str | Path, params: dict[str, Any]) -> pd.DataFrame:
    cohort = params["cohort"]
    frames = [
        read_cycle(Path(raw_dir) / year, suffix, params["components"])
        for year, suffix in params["cycles"].items()
    ]
    df = derive_features(pd.concat(frames, ignore_index=True), cohort)
    keep = df["eligible"] & df["age"].between(cohort["min_age"], cohort["max_age"])
    if cohort.get("exclude_prior_cvd", True):
        keep &= df["prior_cvd"].fillna(0) == 0
    df = df[keep & df["months_followup"].notna()]
    return df.drop(columns=["eligible", "mortstat", "prior_cvd"])


def main(config_path: str = "configs/cv_death_5y.yaml") -> Path:
    from nhanes_cv_risk.config import load_config

    cfg = load_config(config_path)
    download(cfg.params)
    df = build_cohort(cfg.params["raw_dir"], cfg.params)
    cfg.data_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg.data_path, index=False)
    return cfg.data_path


if __name__ == "__main__":
    print(f"Cohort written to {main()}")
