"""Evaluate continuous transmission terminal estimates and both-terminal Rate A screens."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .activs_residual_data import TERMINAL_COLUMNS, loading_percent
from .activs_thermal_features import THERMAL_TARGET

LIMIT_TOLERANCE = THERMAL_TARGET["tolerance_percentage_points"]


def alarm_metrics(truth: np.ndarray, scores: np.ndarray, flags: np.ndarray) -> dict:
    """Measure positive-class screening and false alarms per independent operating point."""
    if (truth.ndim != 2 or truth.shape != scores.shape or flags.shape != truth.shape or not truth.size
            or truth.dtype != bool or flags.dtype != bool or not np.isfinite(scores).all()):
        raise ValueError("Expected aligned two-dimensional scores and Boolean labels and alarms.")
    tp, fp, fn = (int(np.count_nonzero(events)) for events in (truth & flags, ~truth & flags, truth & ~flags))
    tn = int(truth.size - tp - fp - fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "positives": tp + fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "accuracy": (tp + tn) / truth.size,
        "average_precision": float(average_precision_score(truth.ravel(), scores.ravel())) if truth.any() else None,
        "positive_groups": int(truth.any(axis=1).sum()),
        "positive_groups_with_correct_detection": int((truth & flags).any(axis=1).sum()),
        "negative_groups_with_false_alarm": int((~truth.any(axis=1) & flags.any(axis=1)).sum()),
    }


def score_terminals(reference_pq: np.ndarray, estimate_pq: np.ndarray,
                    rating_mva: np.ndarray, cutoff_percent: float) -> dict:
    """Compare source-ordered signed terminal values, physical alarms and a frozen review cutoff."""
    ref = np.asarray(reference_pq, dtype=np.float64)
    estimate = np.asarray(estimate_pq, dtype=np.float64)
    if ref.ndim != 3 or ref.shape != estimate.shape or not ref.size or not np.isfinite(cutoff_percent):
        raise ValueError("Expected nonempty aligned scenarios, terminal estimates and finite cutoff.")
    actual = loading_percent(ref, rating_mva)
    predicted = loading_percent(estimate, rating_mva)
    error = predicted - actual
    absolute = np.abs(error)
    near = (actual >= 90) & (actual <= 110)
    actual_s = np.hypot(ref[..., ::2], ref[..., 1::2])
    estimated_s = np.hypot(estimate[..., ::2], estimate[..., 1::2])
    truth = actual > 100 + LIMIT_TOLERANCE
    return {
        "scenarios": int(actual.shape[0]), "observations": int(actual.size),
        "loading_mae_pp": float(absolute.mean()), "loading_rmse_pp": float(np.sqrt(np.mean(error**2))),
        "max_abs_loading_error_pp": float(absolute.max()), "loading_bias_pp": float(error.mean()),
        "near_limit_ac_band_percent": [90, 110], "near_limit_observations": int(near.sum()),
        "near_limit_mae_pp": float(absolute[near].mean()) if near.any() else None,
        "per_terminal_mae": dict(zip(TERMINAL_COLUMNS, np.abs(estimate - ref).mean(axis=(0, 1)).tolist(), strict=True)),
        "per_terminal_mva_mae": dict(zip(("from_mva", "to_mva"),
                                         np.abs(estimated_s - actual_s).mean(axis=(0, 1)).tolist(), strict=True)),
        "fixed_100": alarm_metrics(truth, predicted, predicted > 100 + LIMIT_TOLERANCE),
        "validation_cutoff_percent": float(cutoff_percent),
        "validation_threshold": alarm_metrics(truth, predicted, predicted >= cutoff_percent),
    }
