"""Target trial emulation: lipid-lowering medication and cardiovascular death (NHANES 2005-2014).

Protocol of the target trial and its emulation
- Eligibility: adults 40-79 without prior CVD whose doctor advised cholesterol medication.
- Strategies: taking prescribed cholesterol medication vs not taking it.
- Time zero: NHANES examination. Follow-up: linked mortality to 2019-12-31 (administrative
  censoring), horizon 10 years.
- Outcome: death from heart or cerebrovascular disease; other deaths are competing events.
- Causal contrast: ATE of the point treatment (prevalent users; see limitations).
- Analysis: propensity score; stabilised, truncated IPTW and overlap weights; weighted
  Aalen-Johansen cumulative incidence; risk difference and ratio at 10 years with bootstrap CIs
  (propensity model refitted in each replicate); weighted cause-specific Cox HR; negative control
  outcome; E-values.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from nhanes_cv_risk.causal.estimators import (
    e_value,
    iptw_weights,
    overlap_weights,
    prepare_covariates,
    propensity_scores,
    standardized_mean_differences,
    weighted_cumulative_incidence,
)
from nhanes_cv_risk.config import ExperimentConfig, load_config


def analysis_frame(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df[df[p["eligibility"]] == 1].copy()
    df = df[df[p["treatment"]].notna()]
    df["sex_male"] = (df["sex"] == "M").astype(float)
    df["treated"] = df[p["treatment"]].astype(int)
    died = df["any_death"] == 1
    df["cause_cvd"] = np.select([died & df["ucod"].isin(p["cvd_causes"]), died], [1, 2], default=0)
    df["cause_nco"] = np.select(
        [died & (df["ucod"] == p["negative_control_cause"]), died], [1, 2], default=0
    )
    return df


def _risks(df, x, cause_col, weights_fn, horizon, seed) -> tuple[float, float]:
    t = df["treated"].to_numpy()
    ps = propensity_scores(x, t, seed)
    w = weights_fn(ps, t)
    grid = np.array([horizon])
    r1 = weighted_cumulative_incidence(
        df["months_followup"].to_numpy()[t == 1],
        df[cause_col].to_numpy()[t == 1],
        1,
        w[t == 1],
        grid,
    )[0]
    r0 = weighted_cumulative_incidence(
        df["months_followup"].to_numpy()[t == 0],
        df[cause_col].to_numpy()[t == 0],
        1,
        w[t == 0],
        grid,
    )[0]
    return float(r1), float(r0)


def _estimate(df, x, cause_col, weights_fn, horizon, n_boot, seed) -> dict:
    r1, r0 = _risks(df, x, cause_col, weights_fn, horizon, seed)
    rng = np.random.default_rng(seed)
    rd_b, rr_b = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(df), len(df))
        b1, b0 = _risks(
            df.iloc[i].reset_index(drop=True),
            x.iloc[i].reset_index(drop=True),
            cause_col,
            weights_fn,
            horizon,
            seed,
        )
        rd_b.append(b1 - b0)
        if b0 > 0 and b1 > 0:
            rr_b.append(b1 / b0)

    def _ci(values: list[float]) -> list[float]:
        # No events in any replicate (e.g. a rare negative control): no interval can be estimated
        if not values:
            return [float("nan"), float("nan")]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    return {
        "risk_treated": r1,
        "risk_untreated": r0,
        "risk_difference": r1 - r0,
        "risk_difference_ci95": _ci(rd_b),
        "risk_ratio": r1 / r0 if r0 > 0 else float("nan"),
        "risk_ratio_ci95": _ci(rr_b),
    }


def run(cfg: ExperimentConfig, out_dir: Path) -> dict:
    p = cfg.params
    horizon, n_boot, seed = int(p["horizon_months"]), int(p["n_bootstrap"]), cfg.seed
    df = analysis_frame(pd.read_parquet(cfg.data_path), p)
    x = prepare_covariates(df, p["confounders"])
    t = df["treated"].to_numpy()

    ps = propensity_scores(x, t, seed)
    truncate = p.get("truncate_percentile")
    w_iptw = iptw_weights(ps, t, stabilized=True, truncate=truncate)
    w_ow = overlap_weights(ps, t)

    def iptw_fn(ps_, t_):
        return iptw_weights(ps_, t_, stabilized=True, truncate=truncate)

    def crude_fn(ps_, t_):
        return np.ones(len(t_))

    estimates = {
        name: _estimate(df, x, "cause_cvd", fn, horizon, n_boot, seed)
        for name, fn in [("crude", crude_fn), ("iptw", iptw_fn), ("overlap", overlap_weights)]
    }
    negative_control = _estimate(df, x, "cause_nco", iptw_fn, horizon, n_boot, seed)

    cox_df = pd.DataFrame(
        {
            "T": df["months_followup"].clip(upper=horizon),
            "E": ((df["cause_cvd"] == 1) & (df["months_followup"] <= horizon)).astype(int),
            "treated": t,
            "w": w_iptw,
        }
    )
    cox = CoxPHFitter().fit(cox_df, "T", "E", weights_col="w", robust=True)
    hr_ci = np.exp(cox.confidence_intervals_.loc["treated"].to_numpy())

    iptw = estimates["iptw"]
    rr_lo, rr_hi = iptw["risk_ratio_ci95"]
    limit = rr_hi if iptw["risk_ratio"] < 1 else rr_lo
    ev_point, ev_ci = e_value(iptw["risk_ratio"], limit)

    ess = lambda w: float(w.sum() ** 2 / (w**2).sum())  # noqa: E731
    summary = {
        "n_eligible": int(len(df)),
        "n_treated": int(t.sum()),
        "n_untreated": int((1 - t).sum()),
        "cvd_deaths_by_horizon": {
            "treated": int(
                ((df["cause_cvd"] == 1) & (df["months_followup"] <= horizon))[t == 1].sum()
            ),
            "untreated": int(
                ((df["cause_cvd"] == 1) & (df["months_followup"] <= horizon))[t == 0].sum()
            ),
        },
        "median_followup_months": float(df["months_followup"].median()),
        "horizon_months": horizon,
        "estimates": estimates,
        "cox_iptw_hr": float(np.exp(cox.params_["treated"])),
        "cox_iptw_hr_ci95": [float(hr_ci[0]), float(hr_ci[1])],
        "negative_control_iptw": negative_control,
        "e_value": {"point": ev_point, "ci": ev_ci},
        "weights": {
            "iptw_max": float(w_iptw.max()),
            "iptw_ess_treated": ess(w_iptw[t == 1]),
            "iptw_ess_untreated": ess(w_iptw[t == 0]),
        },
        "confounders": p["confounders"],
        "not_adjusted": p.get("not_adjusted", []),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    balance = (
        pd.DataFrame(
            {
                "unweighted": standardized_mean_differences(x, t),
                "iptw": standardized_mean_differences(x, t, w_iptw),
                "overlap": standardized_mean_differences(x, t, w_ow),
            }
        )
        .rename_axis("covariate")
        .reset_index()
    )
    balance.to_parquet(out_dir / "balance.parquet", index=False)

    pd.DataFrame({"ps": ps, "treated": t}).to_parquet(out_dir / "propensity.parquet", index=False)

    grid = np.arange(0, horizon + 1, 3)
    curves = []
    for method, w in [("Unadjusted", np.ones(len(t))), ("IPTW", w_iptw)]:
        for arm, label in [(1, "Taking medication"), (0, "Not taking")]:
            m = t == arm
            cif = weighted_cumulative_incidence(
                df["months_followup"].to_numpy()[m], df["cause_cvd"].to_numpy()[m], 1, w[m], grid
            )
            curves.append(
                pd.DataFrame({"months": grid, "cif": cif, "arm": label, "method": method})
            )
    pd.concat(curves).to_parquet(out_dir / "curves.parquet", index=False)
    return summary


def main(config_path: str = "configs/causal_lipid_lowering.yaml") -> dict:
    cfg = load_config(config_path)
    return run(cfg, Path(cfg.params["results_dir"]))


if __name__ == "__main__":
    import sys

    print(json.dumps(main(*sys.argv[1:]), indent=2))
