.PHONY: setup macos-libomp test lint format cohort train dashboard

setup:
	uv venv --python 3.12 .venv && uv pip install -e ".[dev,dashboard,ml]"
	@if [ "$$(uname)" = "Darwin" ]; then $(MAKE) macos-libomp; fi

# XGBoost needs OpenMP on macOS: reuse the libomp bundled with scikit-learn (no Homebrew needed)
macos-libomp:
	.venv/bin/python scripts/link_libomp.py

test:
	.venv/bin/pytest --cov=nhanes_cv_risk

lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

format:
	.venv/bin/ruff check --fix . && .venv/bin/ruff format .

# NHANES 2005-2014 + linked mortality (downloads ~115 MB from CDC on first run)
cohort:
	.venv/bin/python -m nhanes_cv_risk.cohorts.nhanes

train:
	.venv/bin/python -m nhanes_cv_risk.models.train_prediction

dashboard:
	.venv/bin/streamlit run dashboard/app.py
