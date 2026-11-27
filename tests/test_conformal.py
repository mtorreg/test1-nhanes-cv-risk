import numpy as np

from nhanes_cv_risk.models.conformal import (
    coverage,
    fit_class_thresholds,
    predict_sets,
    set_labels,
)


def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(rng.normal(0.08 + 0.3 * y, 0.1), 0.001, 0.999)
    return p, y


def test_class_conditional_coverage_holds_for_rare_class() -> None:
    p_cal, y_cal = _data(4000, seed=1)
    p_test, y_test = _data(4000, seed=2)

    thresholds = fit_class_thresholds(p_cal, y_cal, alpha=0.1)
    cov = coverage(predict_sets(p_test, thresholds), y_test)

    assert cov["class_0"] >= 0.87
    assert cov["class_1"] >= 0.87  # guaranteed per class, not only on average


def test_set_labels_cover_all_cases() -> None:
    sets = np.array([[True, False], [False, True], [True, True], [False, False]])

    assert set_labels(sets).tolist() == ["Negative", "Positive", "Uncertain (both)", "empty"]


def test_small_calibration_class_gives_trivial_threshold() -> None:
    thresholds = fit_class_thresholds(np.array([0.1, 0.2, 0.9]), np.array([0, 0, 1]), alpha=0.1)

    assert thresholds[1] == 1.0  # too few positives: always include class 1 (safe)
