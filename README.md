# nhanes-cv-risk

Cardiovascular risk in primary prevention on **real, public US population data** (NHANES 2005–2014
with linked mortality to 2019): individual risk prediction with calibrated probabilities and
conformal prediction sets, followed by causal inference and fairness of uncertainty.

> **Data policy:** NHANES and the NCHS Linked Mortality Files are public-use data from the US CDC.
> They are downloaded by the code and never committed. Users must not attempt re-identification.

## Question

Among US adults aged 40–79 **without prior cardiovascular disease**, how well can routine
examination, laboratory and questionnaire data predict **death from heart or cerebrovascular disease
within 5 years**, and how reliable is each individual prediction?

| | |
|---|---|
| Cohort | 14,115 examined adults, 5 NHANES cycles (2005–2014) |
| Outcome | 149 cardiovascular deaths within 5 years (1.06%); other deaths are competing events |
| Predictors | Age, sex, race/ethnicity, income-to-poverty ratio, BMI, waist, blood pressure, HbA1c, total and HDL cholesterol, creatinine, smoking, diabetes, hypertension, BP and cholesterol medication |

## Methods

- Stratified 60/20/20 split: train / conformal calibration / test.
- XGBoost with Platt calibration cross-fitted on the training split.
- **Class-conditional (Mondrian) split conformal prediction**: ≥ 90% coverage guaranteed within each
  class, which matters with a ~1% event rate.
- SHAP global importance and per-patient explanations; bootstrap 95% CI for AUROC.
- Survey weights are not applied: the target is individual risk prediction, not national estimates.

## Results (test split, 2,823 adults, 30 events)

| Metric | Value |
|---|---|
| AUROC (95% CI) | **0.84 (0.77–0.90)** |
| AUPRC (prevalence 0.011) | 0.071 |
| Conformal coverage: CVD death / no CVD death | 100% / 90% |

Most important predictors (mean |SHAP|): age, income-to-poverty ratio, creatinine, waist
circumference and current smoking. Calibration note: XGBoost probabilities were already well
calibrated (ECE 0.004); Platt scaling did not improve them (ECE 0.010).

## Roadmap

| Step | Status |
|---|---|
| Risk prediction with calibration, conformal sets and SHAP | ✅ |
| Causal inference: target trial emulation of lipid-lowering treatment and cardiovascular death | ⏳ |
| Fairness of uncertainty: conformal coverage by sex, race/ethnicity and socioeconomic position | ⏳ |

## Quickstart

Requires Python ≥ 3.11 managed with [uv](https://docs.astral.sh/uv/).

```bash
make setup       # Python 3.12 venv + dependencies (+ OpenMP link on macOS)
make cohort      # download NHANES + linked mortality (~115 MB) and build the cohort
make train       # model, calibration, conformal sets, SHAP -> results/
make dashboard   # Streamlit results dashboard
make test
```

## License

MIT
