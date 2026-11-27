"""nhanes-cv-risk results dashboard. Run with: make dashboard

Pages are generated from the `dashboard:` block of each YAML config.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from nhanes_cv_risk.config import ExperimentConfig, load_config
from nhanes_cv_risk.eda import cumulative_incidence, prevalence_by_group, table_one

REPO = Path(__file__).resolve().parents[1]
DATASETS = {"cv_death_5y": REPO / "configs" / "cv_death_5y.yaml"}

# Reference palette: categorical slots 1-3 (validated all-pairs) and recessive chrome.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT_2, GRID, REFERENCE = "#666666", "#e6e6e6", "#9c9c9c"

LABELS = {
    "age": "Age (years)",
    "sex_male": "Male sex",
    "years_since_prediabetes": "Years since prediabetes",
    "hba1c": "HbA1c (%)",
    "glucose": "Glucose (mg/dL)",
    "bmi": "BMI (kg/m²)",
    "waist_cm": "Waist circumference (cm)",
    "sbp": "Systolic BP (mmHg)",
    "dbp": "Diastolic BP (mmHg)",
    "total_chol": "Total cholesterol (mg/dL)",
    "ldl": "LDL (mg/dL)",
    "hdl": "HDL (mg/dL)",
    "triglycerides": "Triglycerides (mg/dL)",
    "creatinine": "Serum creatinine (mg/dL)",
    "poverty_income_ratio": "Income-to-poverty ratio",
    "n_medications_1y": "Medications started in prior year",
    "hypertension": "Hypertension",
    "hyperlipidemia": "Hyperlipidaemia",
    "obesity": "Obesity",
    "ischemic_heart_disease": "Ischaemic heart disease",
    "current_smoker": "Current smoker",
    "diabetes": "Diabetes (self-reported)",
    "hypertension_dx": "Hypertension (diagnosed)",
    "bp_medication": "On BP medication",
    "cholesterol_medication": "On cholesterol medication",
    "race_mexican_american": "Mexican American",
    "race_other_hispanic": "Other Hispanic",
    "race_white": "Non-Hispanic White",
    "race_black": "Non-Hispanic Black",
    "race_other": "Other race / multiracial",
    "cycle": "NHANES cycle (year)",
}


def label(name: str) -> str:
    return LABELS.get(name, name)


@alt.theme.register("lab", enable=True)
def _theme() -> alt.theme.ThemeConfig:
    axis = {
        "labelColor": TEXT_2,
        "titleColor": TEXT_2,
        "gridColor": GRID,
        "domain": False,
        "tickColor": GRID,
        "labelFontSize": 12,
        "titleFontSize": 12,
        "titleFontWeight": "normal",
    }
    return {
        "config": {
            "view": {"stroke": None},
            "axis": axis,
            "legend": {"labelColor": TEXT_2, "titleColor": TEXT_2, "orient": "top"},
            "font": "sans-serif",
        }
    }


def _scale(mapping: dict[str, str]) -> alt.Scale:
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


def _group_colors(cfg: ExperimentConfig) -> dict[str, str]:
    neg, pos = cfg.dashboard["outcome_labels"]
    return {neg: BLUE, pos: ORANGE}


@st.cache_data
def load_cohort(path: str, target: str, labels: tuple[str, str]) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["group"] = df[target].map(dict(enumerate(labels)))
    return df


@st.cache_data
def load_results(results_dir: str) -> dict:
    d = Path(results_dir)
    return {
        "metrics": json.loads((d / "metrics.json").read_text()),
        "pred": pd.read_parquet(d / "test_predictions.parquet"),
        "roc": pd.read_parquet(d / "roc.parquet"),
        "cal": pd.read_parquet(d / "calibration.parquet"),
        "shap_global": pd.read_parquet(d / "shap_global.parquet"),
        "shap_test": pd.read_parquet(d / "shap_test.parquet"),
    }


def _cohort_path(cfg: ExperimentConfig) -> str:
    return os.environ.get("APP_COHORT_PATH", str(REPO / cfg.data_path))


def _results_path(cfg: ExperimentConfig) -> str:
    default = REPO / cfg.params.get("results_dir", "results/cv_death_5y")
    return os.environ.get("APP_RESULTS_DIR", str(default))


def make_cohort_page(cfg: ExperimentConfig):
    dash = cfg.dashboard
    neg, pos = dash["outcome_labels"]
    colors = _group_colors(cfg)
    years = int(dash["horizon_days"]) // 365

    def page() -> None:
        st.title(f"{dash['dataset']} · Cohort: {dash['title']}")
        st.caption(dash["description"])
        try:
            df = load_cohort(_cohort_path(cfg), cfg.target, (neg, pos))
        except FileNotFoundError:
            st.warning("Cohort not built yet. See the README to build it.")
            return

        f1, f2 = st.columns([1, 2])
        sexes = sorted(df["sex"].dropna().unique())
        chosen = f1.multiselect("Sex", sexes, default=sexes, key=f"{cfg.name}-sex")
        lo, hi = int(df["age"].min()), int(np.ceil(df["age"].max()))
        age = f2.slider(dash["age_label"], lo, hi, (lo, hi), key=f"{cfg.name}-age")
        view = df[df["sex"].isin(chosen) & df["age"].between(*age)]
        if view.empty:
            st.info("No patients match the filters.")
            return

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Patients", f"{len(view):,}")
        k2.metric(pos, f"{int(view[cfg.target].sum()):,}")
        k3.metric(f"{years}-year incidence", f"{view[cfg.target].mean():.1%}")
        k4.metric("Median age", f"{view['age'].median():.0f}")

        st.subheader(f"Cumulative incidence: {dash['outcome_short']}")
        ci = cumulative_incidence(view, cfg.target, dash["days_col"], int(dash["horizon_days"]))
        line = (
            alt.Chart(ci)
            .mark_line(strokeWidth=2, color=ORANGE, interpolate="step-after")
            .encode(
                x=alt.X("years:Q", title="Years since index"),
                y=alt.Y(
                    "cumulative_incidence:Q",
                    title="Cumulative incidence",
                    axis=alt.Axis(format="%"),
                ),
            )
        )
        hover = alt.selection_point(fields=["years"], nearest=True, on="pointerover", empty=False)
        points = (
            alt.Chart(ci)
            .mark_point(size=80, filled=True, color=ORANGE)
            .encode(
                x="years:Q",
                y="cumulative_incidence:Q",
                opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                tooltip=[
                    alt.Tooltip("years:Q", title="Years", format=".1f"),
                    alt.Tooltip("cumulative_incidence:Q", title="Cumulative", format=".2%"),
                ],
            )
            .add_params(hover)
        )
        st.altair_chart((line + points).properties(height=280), width="stretch")

        left, right = st.columns(2)
        continuous = dash["continuous"]
        with left:
            st.subheader("Baseline distribution by outcome")
            default = "hba1c" if "hba1c" in continuous else continuous[0]
            var = st.selectbox(
                "Variable",
                continuous,
                index=continuous.index(default),
                format_func=label,
                key=f"{cfg.name}-var",
            )
            data = view[[var, "group"]].dropna()
            bins = np.histogram_bin_edges(data[var], bins=20)
            hist = (
                data.assign(bin=pd.cut(data[var], bins, include_lowest=True).apply(lambda b: b.mid))
                .groupby(["group", "bin"], observed=False)
                .size()
                .rename("n")
                .reset_index()
            )
            hist["bin"] = hist["bin"].astype(float)
            hist["share"] = hist["n"] / hist.groupby("group")["n"].transform("sum")
            dist = (
                alt.Chart(hist)
                .mark_line(strokeWidth=2, interpolate="step")
                .encode(
                    x=alt.X("bin:Q", title=label(var)),
                    y=alt.Y("share:Q", title="Share of group", axis=alt.Axis(format="%")),
                    color=alt.Color("group:N", scale=_scale(colors), title=None),
                    tooltip=[
                        alt.Tooltip("group:N", title="Group"),
                        alt.Tooltip("bin:Q", title=label(var), format=".1f"),
                        alt.Tooltip("share:Q", title="Share", format=".1%"),
                        alt.Tooltip("n:Q", title="Patients"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(dist, width="stretch")
            st.caption(f"Missing: {view[var].isna().mean():.0%} of patients.")

        with right:
            st.subheader("Risk factors and treatments by outcome")
            prev = prevalence_by_group(view, "group", dash["binary"])
            prev["condition"] = prev["condition"].map(label)
            bars = (
                alt.Chart(prev)
                .mark_bar(cornerRadiusEnd=4, height={"band": 0.8})
                .encode(
                    y=alt.Y("condition:N", title=None, sort="-x"),
                    yOffset=alt.YOffset("group:N", sort=list(colors)),
                    x=alt.X("prevalence:Q", title="Prevalence", axis=alt.Axis(format="%")),
                    color=alt.Color("group:N", scale=_scale(colors), title=None),
                    stroke=alt.value("white"),
                    strokeWidth=alt.value(2),
                    tooltip=[
                        alt.Tooltip("condition:N", title="Variable"),
                        alt.Tooltip("group:N", title="Group"),
                        alt.Tooltip("prevalence:Q", title="Prevalence", format=".1%"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(bars, width="stretch")

        st.subheader("Baseline characteristics (Table 1)")
        t1 = table_one(view, cfg.target, continuous=continuous, binary=dash["binary"])
        t1["variable"] = t1["variable"].map(label)
        t1 = t1.rename(columns={"0": neg, "1": pos, "missing_%": "Missing %"})
        st.dataframe(t1, hide_index=True, width="stretch")

        st.subheader("Data completeness")
        miss = (
            view[continuous]
            .isna()
            .mean()
            .rename("missing")
            .rename_axis("variable")
            .reset_index()
            .assign(variable=lambda d: d["variable"].map(label))
        )
        miss_chart = (
            alt.Chart(miss)
            .mark_bar(cornerRadiusEnd=4, color=BLUE)
            .encode(
                y=alt.Y("variable:N", title=None, sort="-x"),
                x=alt.X(
                    "missing:Q",
                    title="Missing values",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                tooltip=[
                    alt.Tooltip("variable:N", title="Variable"),
                    alt.Tooltip("missing:Q", title="Missing", format=".0%"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(miss_chart, width="stretch")

        with st.expander("Patient-level data"):
            st.dataframe(view.drop(columns=["group"]), hide_index=True, width="stretch")

    return page


def _diagonal(max_v: float = 1.0) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"x": [0, max_v], "y": [0, max_v]}))
        .mark_line(strokeDash=[4, 4], strokeWidth=1, color=REFERENCE)
        .encode(x="x:Q", y="y:Q")
    )


def make_model_page(cfg: ExperimentConfig):
    dash = cfg.dashboard
    neg, pos = dash["outcome_labels"]
    set_names = {"Negative": f"No {dash['outcome_short']}", "Positive": dash["outcome_short"]}
    set_colors = {
        set_names["Negative"]: BLUE,
        set_names["Positive"]: ORANGE,
        "Uncertain (both)": AQUA,
    }
    cal_colors = {"Calibrated (Platt)": BLUE, "Uncalibrated": AQUA}

    def page() -> None:
        st.title(f"{dash['dataset']} · Model & uncertainty: {dash['title']}")
        st.caption(
            "XGBoost. Platt calibration cross-fitted on the training split, class-conditional "
            "conformal prediction sets fitted on a held-out calibration split, all metrics on an "
            "untouched test split (60/20/20, stratified)."
        )
        try:
            r = load_results(_results_path(cfg))
        except FileNotFoundError:
            st.warning("No results yet. Train the model first (see the README).")
            return
        m, cov = r["metrics"], r["metrics"]["conformal"]
        lo, hi = m["auroc_ci95"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("AUROC (test)", f"{m['auroc']:.2f}", help=f"95% bootstrap CI {lo:.2f}–{hi:.2f}")
        k2.metric("AUPRC", f"{m['auprc']:.3f}", help=f"Prevalence {m['prevalence_test']:.3f}")
        k3.metric("Brier (calibrated)", f"{m['brier_calibrated']:.4f}")
        k4.metric(
            f"Conformal coverage: {dash['outcome_short']}",
            f"{cov['class_1']:.0%}",
            help="Target ≥ 90% per class",
        )
        st.caption(
            f"Test split: {m['n_test']:,} patients, {m['events_test']} events "
            f"(prevalence {m['prevalence_test']:.1%}). AUROC 95% CI {lo:.2f}–{hi:.2f}."
        )
        st.info(f"**Reading the results.** {dash['results_note']}")

        left, right = st.columns(2)
        with left:
            st.subheader("ROC curve")
            roc = (
                alt.Chart(r["roc"])
                .mark_line(strokeWidth=2, color=BLUE, interpolate="step-after")
                .encode(
                    x=alt.X("fpr:Q", title="False positive rate"),
                    y=alt.Y("tpr:Q", title="True positive rate"),
                    tooltip=[
                        alt.Tooltip("fpr:Q", title="FPR", format=".2f"),
                        alt.Tooltip("tpr:Q", title="TPR", format=".2f"),
                    ],
                )
            )
            st.altair_chart((_diagonal() + roc).properties(height=300), width="stretch")
        with right:
            st.subheader("Calibration (reliability diagram)")
            cal = r["cal"]
            max_p = float(max(cal["predicted"].max(), cal["observed"].max()) * 1.1)
            enc = dict(
                x=alt.X(
                    "predicted:Q", title="Mean predicted risk", scale=alt.Scale(domain=[0, max_p])
                ),
                y=alt.Y(
                    "observed:Q", title="Observed frequency", scale=alt.Scale(domain=[0, max_p])
                ),
                color=alt.Color("model:N", scale=_scale(cal_colors), title=None),
                tooltip=[
                    alt.Tooltip("model:N", title="Model"),
                    alt.Tooltip("predicted:Q", title="Predicted", format=".3f"),
                    alt.Tooltip("observed:Q", title="Observed", format=".3f"),
                ],
            )
            lines = alt.Chart(cal).mark_line(strokeWidth=2).encode(**enc)
            pts = alt.Chart(cal).mark_point(size=80, filled=True).encode(**enc)
            st.altair_chart(
                (_diagonal(max_p) + lines + pts).properties(height=300), width="stretch"
            )
            st.caption(
                f"Expected calibration error: uncalibrated {m['ece_raw']:.3f}, calibrated "
                f"{m['ece_calibrated']:.3f}. Dashed line = perfect calibration."
            )

        left, right = st.columns(2)
        with left:
            st.subheader("Global feature importance (mean |SHAP|)")
            sg = r["shap_global"].assign(name=lambda d: d["feature"].map(label))
            imp = (
                alt.Chart(sg)
                .mark_bar(cornerRadiusEnd=4, color=BLUE)
                .encode(
                    y=alt.Y("name:N", title=None, sort="-x"),
                    x=alt.X("mean_abs_shap:Q", title="Mean |SHAP| (log-odds)"),
                    tooltip=[
                        alt.Tooltip("name:N", title="Feature"),
                        alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP|", format=".3f"),
                    ],
                )
                .properties(height=380)
            )
            st.altair_chart(imp, width="stretch")
        with right:
            st.subheader(f"Conformal prediction sets ({1 - m['conformal_alpha']:.0%})")
            pred = r["pred"].assign(
                true_class=lambda d: d["y"].map({0: neg, 1: pos}),
                prediction_set=lambda d: d["prediction_set"].replace(set_names),
            )
            counts = (
                pred.groupby(["true_class", "prediction_set"])
                .size()
                .rename("patients")
                .reset_index()
            )
            counts["share"] = counts["patients"] / counts.groupby("true_class")[
                "patients"
            ].transform("sum")
            sets = (
                alt.Chart(counts)
                .mark_bar(cornerRadiusEnd=4, height={"band": 0.8})
                .encode(
                    y=alt.Y("true_class:N", title="True outcome"),
                    yOffset=alt.YOffset("prediction_set:N", sort=list(set_colors)),
                    x=alt.X(
                        "share:Q", title="Share of true-outcome group", axis=alt.Axis(format="%")
                    ),
                    color=alt.Color(
                        "prediction_set:N", title="Prediction set", scale=_scale(set_colors)
                    ),
                    stroke=alt.value("white"),
                    strokeWidth=alt.value(2),
                    tooltip=[
                        alt.Tooltip("true_class:N", title="True outcome"),
                        alt.Tooltip("prediction_set:N", title="Prediction set"),
                        alt.Tooltip("patients:Q", title="Patients"),
                        alt.Tooltip("share:Q", title="Share", format=".0%"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(sets, width="stretch")
            st.caption(
                f"Coverage: {neg} {cov['class_0']:.0%}, {pos} {cov['class_1']:.0%} "
                f"(target ≥ {1 - m['conformal_alpha']:.0%} each). Mean set size "
                f"{cov['mean_set_size']:.2f}."
            )

        st.subheader("Patient explorer")
        pred = r["pred"].sort_values("p_calibrated", ascending=False)
        risk = pred.set_index("patient_id")["p_calibrated"]
        pid = st.selectbox(
            "Test patient (sorted by predicted risk)",
            pred["patient_id"],
            format_func=lambda p: f"{str(p)[:8]} · risk {risk.loc[p]:.1%}",
            key=f"{cfg.name}-patient",
        )
        row = pred.set_index("patient_id").loc[pid]
        c1, c2, c3 = st.columns(3)
        c1.metric(
            f"Calibrated {int(dash['horizon_days']) // 365}-year risk", f"{row['p_calibrated']:.1%}"
        )
        c2.metric("Prediction set", set_names.get(row["prediction_set"], row["prediction_set"]))
        c3.metric("Actual outcome", pos if int(row["y"]) == 1 else neg)
        local = r["shap_test"][r["shap_test"]["patient_id"] == pid].copy()
        local["name"] = local["feature"].map(label)
        local["direction"] = np.where(local["shap"] >= 0, "Raises risk", "Lowers risk")
        local = local.reindex(local["shap"].abs().sort_values(ascending=False).index).head(10)
        contrib = (
            alt.Chart(local)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                y=alt.Y(
                    "name:N",
                    title=None,
                    sort=alt.EncodingSortField("shap", op="max", order="descending"),
                ),
                x=alt.X("shap:Q", title="SHAP contribution (log-odds)"),
                color=alt.Color(
                    "direction:N",
                    title=None,
                    scale=_scale({"Raises risk": ORANGE, "Lowers risk": BLUE}),
                ),
                tooltip=[
                    alt.Tooltip("name:N", title="Feature"),
                    alt.Tooltip("value:Q", title="Value", format=".2f"),
                    alt.Tooltip("shap:Q", title="SHAP", format=".3f"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(contrib, width="stretch")
        with st.expander("Test predictions (table)"):
            st.dataframe(pred, hide_index=True, width="stretch")

    return page


ARM_COLORS = {"Taking medication": BLUE, "Not taking": ORANGE}
PROTOCOL = pd.DataFrame(
    [
        (
            "Eligibility",
            "Adults 40–79 without CVD",
            "NHANES 2005–2014 participants whose doctor "
            "advised cholesterol medication (both arms share the indication)",
        ),
        (
            "Treatment strategies",
            "Take vs do not take lipid-lowering medication",
            "Self-reported: now taking prescribed cholesterol medication, or not",
        ),
        ("Assignment", "Randomised", "Emulated with propensity-score weighting (IPTW, overlap)"),
        ("Time zero", "Randomisation", "NHANES examination"),
        (
            "Outcome",
            "Cardiovascular death",
            "Heart or cerebrovascular death (linked records); other deaths are competing events",
        ),
        ("Follow-up", "10 years", "To 2019-12-31; administrative censoring of later cycles"),
        ("Causal contrast", "Intention-to-treat", "Point treatment among prevalent users"),
        (
            "Analysis",
            "Risk difference / ratio",
            "Weighted Aalen–Johansen at 10 years; bootstrap "
            "CIs; weighted Cox HR; negative control; E-value",
        ),
    ],
    columns=["Component", "Target trial", "Emulation in NHANES"],
)


def _causal_dir(cfg: ExperimentConfig) -> str:
    return os.environ.get("APP_CAUSAL_DIR", str(REPO / cfg.params["results_dir"]))


@st.cache_data
def load_causal(results_dir: str) -> dict:
    d = Path(results_dir)
    return {
        "summary": json.loads((d / "summary.json").read_text()),
        "balance": pd.read_parquet(d / "balance.parquet"),
        "ps": pd.read_parquet(d / "propensity.parquet"),
        "curves": pd.read_parquet(d / "curves.parquet"),
    }


def make_causal_page(cfg: ExperimentConfig):
    def page() -> None:
        st.title("Causal inference · Lipid-lowering medication and cardiovascular death")
        st.caption(
            "Target trial emulation on NHANES 2005–2014 with linked mortality. Observational "
            "estimates: they are only as good as the assumptions listed below."
        )
        try:
            r = load_causal(_causal_dir(cfg))
        except FileNotFoundError:
            st.warning("No results yet. Run `make causal` first.")
            return
        s = r["summary"]
        iptw = s["estimates"]["iptw"]
        years = s["horizon_months"] // 12

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Eligible (advised treatment)", f"{s['n_eligible']:,}")
        k2.metric("Taking / not taking", f"{s['n_treated']:,} / {s['n_untreated']:,}")
        deaths = s["cvd_deaths_by_horizon"]
        k3.metric(f"CVD deaths by {years} years", f"{deaths['treated'] + deaths['untreated']}")
        lo, hi = iptw["risk_ratio_ci95"]
        k4.metric(
            f"Risk ratio at {years} years (IPTW)",
            f"{iptw['risk_ratio']:.2f}",
            help=f"95% bootstrap CI {lo:.2f}–{hi:.2f}",
        )

        st.subheader("Target trial protocol")
        st.dataframe(PROTOCOL, hide_index=True, width="stretch")
        st.caption(
            "Lipids measured at the exam (total and HDL cholesterol) are **not** adjusted for: "
            "in treated participants they were measured after treatment started, so they are "
            "mediators."
        )

        st.subheader(f"Estimates ({years}-year cardiovascular death)")
        rows = []
        labels = {
            "crude": "Unadjusted",
            "iptw": "IPTW (stabilised, truncated)",
            "overlap": "Overlap weights",
        }
        for key, name in labels.items():
            e = s["estimates"][key]
            rows.append(
                {
                    "estimate": name,
                    "kind": "Risk ratio",
                    "value": e["risk_ratio"],
                    "lo": e["risk_ratio_ci95"][0],
                    "hi": e["risk_ratio_ci95"][1],
                }
            )
        rows.append(
            {
                "estimate": "Cox hazard ratio (IPTW)",
                "kind": "Hazard ratio",
                "value": s["cox_iptw_hr"],
                "lo": s["cox_iptw_hr_ci95"][0],
                "hi": s["cox_iptw_hr_ci95"][1],
            }
        )
        nco = s["negative_control_iptw"]
        rows.append(
            {
                "estimate": "Negative control: accidental death (IPTW)",
                "kind": "Negative control",
                "value": nco["risk_ratio"],
                "lo": nco["risk_ratio_ci95"][0],
                "hi": nco["risk_ratio_ci95"][1],
            }
        )
        forest = pd.DataFrame(rows)
        kind_colors = {"Risk ratio": BLUE, "Hazard ratio": BLUE, "Negative control": AQUA}
        order = forest["estimate"].tolist()
        x_scale = alt.Scale(type="log", domain=[0.2, 8])
        base = alt.Chart(forest).encode(y=alt.Y("estimate:N", title=None, sort=order))
        rules = base.mark_rule(strokeWidth=2).encode(
            x=alt.X("lo:Q", scale=x_scale, title="Ratio (log scale; < 1 favours treatment)"),
            x2="hi:Q",
            color=alt.Color("kind:N", scale=_scale(kind_colors), title=None),
        )
        dots = base.mark_point(size=90, filled=True).encode(
            x=alt.X("value:Q", scale=x_scale),
            color=alt.Color("kind:N", scale=_scale(kind_colors), title=None),
            tooltip=[
                alt.Tooltip("estimate:N", title="Estimate"),
                alt.Tooltip("value:Q", title="Point", format=".2f"),
                alt.Tooltip("lo:Q", title="95% CI low", format=".2f"),
                alt.Tooltip("hi:Q", title="95% CI high", format=".2f"),
            ],
        )
        null = (
            alt.Chart(pd.DataFrame({"x": [1.0]}))
            .mark_rule(strokeDash=[4, 4], color=REFERENCE)
            .encode(x="x:Q")
        )
        st.altair_chart((null + rules + dots).properties(height=230), width="stretch")
        table = pd.DataFrame(
            [
                {
                    "Method": labels[k],
                    "Risk taking": f"{e['risk_treated']:.1%}",
                    "Risk not taking": f"{e['risk_untreated']:.1%}",
                    "Risk difference (95% CI)": f"{e['risk_difference']:+.1%} "
                    f"({e['risk_difference_ci95'][0]:+.1%} to {e['risk_difference_ci95'][1]:+.1%})",
                    "Risk ratio (95% CI)": f"{e['risk_ratio']:.2f} "
                    f"({e['risk_ratio_ci95'][0]:.2f}–{e['risk_ratio_ci95'][1]:.2f})",
                }
                for k, e in s["estimates"].items()
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        ev = s["e_value"]
        st.caption(
            f"E-value {ev['point']:.2f} (CI limit {ev['ci']:.2f}): an unmeasured confounder would "
            f"need a risk ratio of at least {ev['point']:.2f} with both treatment and outcome to "
            "explain away the point estimate. Bootstrap CIs refit the propensity model in each "
            "replicate."
        )

        st.subheader("Cumulative incidence of cardiovascular death")
        curves = r["curves"].assign(years=lambda d: d["months"] / 12)
        cif = (
            alt.Chart(curves)
            .mark_line(strokeWidth=2, interpolate="step-after")
            .encode(
                x=alt.X("years:Q", title="Years since examination"),
                y=alt.Y("cif:Q", title="Cumulative incidence", axis=alt.Axis(format="%")),
                color=alt.Color("arm:N", scale=_scale(ARM_COLORS), title=None),
                tooltip=[
                    alt.Tooltip("method:N", title="Analysis"),
                    alt.Tooltip("arm:N", title="Arm"),
                    alt.Tooltip("years:Q", title="Years", format=".1f"),
                    alt.Tooltip("cif:Q", title="Cumulative incidence", format=".2%"),
                ],
            )
            .properties(height=260, width=360)
            .facet(column=alt.Column("method:N", title=None, sort=["Unadjusted", "IPTW"]))
        )
        st.altair_chart(cif)
        st.caption(
            "Weighted Aalen–Johansen estimator; non-cardiovascular deaths are competing events."
        )

        left, right = st.columns(2)
        with left:
            st.subheader("Propensity score overlap")
            ps = r["ps"].assign(
                arm=lambda d: d["treated"].map({1: "Taking medication", 0: "Not taking"})
            )
            hist = (
                alt.Chart(ps)
                .transform_bin("bin", "ps", bin=alt.Bin(maxbins=30))
                .transform_aggregate(n="count()", groupby=["arm", "bin"])
                .transform_joinaggregate(total="sum(n)", groupby=["arm"])
                .transform_calculate(share="datum.n / datum.total")
                .mark_line(strokeWidth=2, interpolate="step")
                .encode(
                    x=alt.X("bin:Q", title="Propensity score (probability of taking medication)"),
                    y=alt.Y("share:Q", title="Share of arm", axis=alt.Axis(format="%")),
                    color=alt.Color("arm:N", scale=_scale(ARM_COLORS), title=None),
                    tooltip=[
                        alt.Tooltip("arm:N"),
                        alt.Tooltip("bin:Q", format=".2f"),
                        alt.Tooltip("share:Q", format=".1%"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(hist, width="stretch")
            w = s["weights"]
            st.caption(
                f"Max stabilised IPTW weight {w['iptw_max']:.1f} (truncated at the 99th "
                f"percentile). Effective sample size: {w['iptw_ess_treated']:.0f} taking, "
                f"{w['iptw_ess_untreated']:.0f} not taking."
            )
        with right:
            st.subheader("Covariate balance (love plot)")
            bal = r["balance"][~r["balance"]["covariate"].str.endswith("_missing")]
            bal = bal.melt(id_vars="covariate", var_name="weighting", value_name="smd")
            bal["abs_smd"] = bal["smd"].abs()
            bal["weighting"] = bal["weighting"].map(
                {"unweighted": "Unweighted", "iptw": "IPTW", "overlap": "Overlap weights"}
            )
            bal["name"] = bal["covariate"].map(label)
            w_colors = {"Unweighted": ORANGE, "IPTW": BLUE, "Overlap weights": AQUA}
            love = (
                alt.Chart(bal)
                .mark_point(size=70, filled=True)
                .encode(
                    y=alt.Y(
                        "name:N",
                        title=None,
                        sort=alt.EncodingSortField("abs_smd", op="max", order="descending"),
                    ),
                    x=alt.X("abs_smd:Q", title="|Standardised mean difference|"),
                    color=alt.Color("weighting:N", scale=_scale(w_colors), title=None),
                    tooltip=[
                        alt.Tooltip("name:N", title="Covariate"),
                        alt.Tooltip("weighting:N"),
                        alt.Tooltip("smd:Q", title="SMD", format=".3f"),
                    ],
                )
            )
            threshold = (
                alt.Chart(pd.DataFrame({"x": [0.1]}))
                .mark_rule(strokeDash=[4, 4], color=REFERENCE)
                .encode(x="x:Q")
            )
            st.altair_chart((threshold + love).properties(height=420), width="stretch")
            st.caption("Dashed line: |SMD| = 0.1, the usual balance threshold.")

        st.subheader("Assumptions and limitations")
        st.markdown(
            "- **Prevalent users:** NHANES does not record when treatment started, so survivors "
            "of early treatment are over-represented (favours treatment).\n"
            "- **Healthy-adherer bias:** people who follow advice may be healthier in unmeasured "
            "ways. The negative control (accidental death) was meant to detect this, but with "
            "very few events it is **uninformative**.\n"
            "- **No unmeasured confounding** is assumed given the covariates listed; the E-value "
            "quantifies how strong a violation would have to be.\n"
            "- **Self-reported treatment** at a single time point; no information on adherence or "
            "switching during follow-up.\n"
            "- **Precision:** about 120 events; confidence intervals include no effect. The "
            "direction and size agree with randomised trials of statins, but this analysis alone "
            "is not conclusive.\n"
            "- Survey weights are not applied: estimates refer to the analysed sample, not the US "
            "population."
        )

    return page


def coming_soon(title: str, what: str):
    def page() -> None:
        st.title(title)
        st.info(f"Coming soon: {what}")

    return page


CONFIGS = {key: load_config(path) for key, path in DATASETS.items()}
CAUSAL_CFG = load_config(REPO / "configs" / "causal_lipid_lowering.yaml")

st.set_page_config(page_title="nhanes-cv-risk", layout="wide")
nav = st.navigation(
    {
        "Prediction": [
            st.Page(
                make_cohort_page(CONFIGS["cv_death_5y"]),
                title="Cohort exploration",
                url_path="cohort",
                default=True,
            ),
            st.Page(
                make_model_page(CONFIGS["cv_death_5y"]),
                title="Model & uncertainty",
                url_path="model",
            ),
        ],
        "Causal inference": [
            st.Page(
                make_causal_page(CAUSAL_CFG),
                title="Lipid-lowering treatment",
                url_path="causal",
            ),
        ],
        "Coming soon": [
            st.Page(
                coming_soon(
                    "Fairness of uncertainty",
                    "conformal coverage by sex, race/ethnicity and socioeconomic position.",
                ),
                title="Fairness of uncertainty",
                url_path="fairness",
            ),
        ],
    }
)
nav.run()
