"""5-year cardiovascular death model with calibration, conformal prediction sets and SHAP.

Data split (stratified, seeded): 60% train / 20% conformal calibration / 20% test.
- Probability calibration (Platt) is cross-fitted on the training split (5 folds), so the
  calibration split is used only for conformal thresholds (keeps exchangeability).
- All metrics are computed once, on the untouched test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from nhanes_cv_risk.config import ExperimentConfig, load_config
from nhanes_cv_risk.models.conformal import (
    coverage,
    fit_class_thresholds,
    predict_sets,
    set_labels,
)

NON_FEATURES = {"patient_id", "index_date", "cycle", "sex"}


def feature_matrix(df: pd.DataFrame, target: str, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    drop = [
        c
        for c in df.columns
        if c in NON_FEATURES or c in exclude or c == target or c.startswith("days_")
    ]
    x = df.drop(columns=drop)
    x.insert(1, "sex_male", (df["sex"] == "M").astype(int))
    return x.astype(float)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def bootstrap_auc(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            aucs.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def train(cfg: ExperimentConfig, out_dir: Path) -> dict:
    p = cfg.params
    df = pd.read_parquet(cfg.data_path)
    exclude = tuple(p.get("exclude_features", ()))
    x, y = feature_matrix(df, cfg.target, exclude), df[cfg.target].to_numpy()

    idx = np.arange(len(df))
    i_train, i_rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=cfg.seed)
    i_cal, i_test = train_test_split(
        i_rest, test_size=0.5, stratify=y[i_rest], random_state=cfg.seed
    )

    xgb_params = dict(
        n_estimators=int(p["n_estimators"]),
        max_depth=int(p["max_depth"]),
        learning_rate=float(p.get("learning_rate", 0.05)),
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=cfg.seed,
    )
    base = XGBClassifier(**xgb_params).fit(x.iloc[i_train], y[i_train])
    calibrated = CalibratedClassifierCV(
        XGBClassifier(**xgb_params), method=p["calibration"], cv=5
    ).fit(x.iloc[i_train], y[i_train])

    p_cal_split = calibrated.predict_proba(x.iloc[i_cal])[:, 1]
    thresholds = fit_class_thresholds(p_cal_split, y[i_cal], alpha=float(p["conformal_alpha"]))

    x_test, y_test = x.iloc[i_test], y[i_test]
    p_raw = base.predict_proba(x_test)[:, 1]
    p_cal = calibrated.predict_proba(x_test)[:, 1]
    sets = predict_sets(p_cal, thresholds)

    auc_lo, auc_hi = bootstrap_auc(y_test, p_cal, int(p.get("n_bootstrap", 1000)), cfg.seed)
    metrics = {
        "n_train": len(i_train),
        "n_calibration": len(i_cal),
        "n_test": len(i_test),
        "events_test": int(y_test.sum()),
        "prevalence_test": float(y_test.mean()),
        "auroc": float(roc_auc_score(y_test, p_cal)),
        "auroc_ci95": [auc_lo, auc_hi],
        "auprc": float(average_precision_score(y_test, p_cal)),
        "brier_raw": float(brier_score_loss(y_test, p_raw)),
        "brier_calibrated": float(brier_score_loss(y_test, p_cal)),
        "ece_raw": expected_calibration_error(y_test, p_raw),
        "ece_calibrated": expected_calibration_error(y_test, p_cal),
        "conformal_alpha": float(p["conformal_alpha"]),
        "conformal_thresholds": thresholds,
        "conformal": coverage(sets, y_test),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    pd.DataFrame(
        {
            "patient_id": df["patient_id"].iloc[i_test].to_numpy(),
            "y": y_test,
            "p_raw": p_raw,
            "p_calibrated": p_cal,
            "prediction_set": set_labels(sets),
        }
    ).to_parquet(out_dir / "test_predictions.parquet", index=False)

    fpr, tpr, _ = roc_curve(y_test, p_cal)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_parquet(out_dir / "roc.parquet", index=False)

    rows = []
    for name, probs in (("Uncalibrated", p_raw), ("Calibrated (Platt)", p_cal)):
        frac, mean_pred = calibration_curve(y_test, probs, n_bins=5, strategy="quantile")
        rows += [
            {"model": name, "predicted": m, "observed": f}
            for m, f in zip(mean_pred, frac, strict=True)
        ]
    pd.DataFrame(rows).to_parquet(out_dir / "calibration.parquet", index=False)

    sv = shap.TreeExplainer(base).shap_values(x_test)
    shap_df = pd.DataFrame(sv, columns=x.columns)
    (
        shap_df.abs()
        .mean()
        .sort_values(ascending=False)
        .rename("mean_abs_shap")
        .rename_axis("feature")
        .reset_index()
        .to_parquet(out_dir / "shap_global.parquet", index=False)
    )
    long = shap_df.assign(patient_id=df["patient_id"].iloc[i_test].to_numpy()).melt(
        id_vars="patient_id", var_name="feature", value_name="shap"
    )
    values = x_test.assign(patient_id=df["patient_id"].iloc[i_test].to_numpy()).melt(
        id_vars="patient_id", var_name="feature", value_name="value"
    )
    long.merge(values, on=["patient_id", "feature"]).to_parquet(
        out_dir / "shap_test.parquet", index=False
    )
    return metrics


def main(config_path: str = "configs/cv_death_5y.yaml") -> dict:
    cfg = load_config(config_path)
    return train(cfg, Path(cfg.params.get("results_dir", "results/cv_death_5y")))


if __name__ == "__main__":
    import sys

    print(json.dumps(main(*sys.argv[1:]), indent=2))
