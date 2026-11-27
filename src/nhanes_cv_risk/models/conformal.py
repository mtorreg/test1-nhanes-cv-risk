"""Class-conditional (Mondrian) split conformal prediction for binary classifiers.

With a rare outcome, marginal conformal guarantees can be met by almost ignoring the positive
class. Computing one threshold per class guarantees >= 1 - alpha coverage *within each class*.
"""

from __future__ import annotations

import numpy as np


def fit_class_thresholds(p_pos: np.ndarray, y: np.ndarray, alpha: float) -> dict[int, float]:
    """Nonconformity score = 1 - p(true class). Returns the conformal quantile per class."""
    p_pos, y = np.asarray(p_pos, dtype=float), np.asarray(y, dtype=int)
    thresholds = {}
    for cls in (0, 1):
        p_true = p_pos[y == cls] if cls == 1 else 1 - p_pos[y == cls]
        scores = np.sort(1 - p_true)
        n = len(scores)
        if n == 0:
            raise ValueError(f"No calibration examples for class {cls}")
        rank = int(np.ceil((n + 1) * (1 - alpha)))
        thresholds[cls] = 1.0 if rank > n else float(scores[rank - 1])
    return thresholds


def predict_sets(p_pos: np.ndarray, thresholds: dict[int, float]) -> np.ndarray:
    """Boolean matrix (n, 2): column k is True when class k is in the prediction set."""
    p_pos = np.asarray(p_pos, dtype=float)
    include_0 = p_pos <= thresholds[0]  # score for class 0 = 1 - (1 - p_pos)
    include_1 = (1 - p_pos) <= thresholds[1]
    return np.column_stack([include_0, include_1])


def set_labels(sets: np.ndarray) -> np.ndarray:
    labels = np.full(len(sets), "empty", dtype=object)
    labels[sets[:, 0] & ~sets[:, 1]] = "Negative"
    labels[~sets[:, 0] & sets[:, 1]] = "Positive"
    labels[sets[:, 0] & sets[:, 1]] = "Uncertain (both)"
    return labels


def coverage(sets: np.ndarray, y: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    covered = sets[np.arange(len(y)), y]
    return {
        "marginal": float(covered.mean()),
        "class_0": float(covered[y == 0].mean()) if (y == 0).any() else float("nan"),
        "class_1": float(covered[y == 1].mean()) if (y == 1).any() else float("nan"),
        "mean_set_size": float(sets.sum(axis=1).mean()),
    }
