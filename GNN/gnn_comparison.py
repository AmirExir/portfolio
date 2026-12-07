"""Agreement between a live GNN violation screen and its accepted AC reference."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class AlertComparison:
    """Confusion counts across equipment assessed by both methods in one operating point."""

    detected: int
    false_alerts: int
    missed: int
    in_range: int

    @property
    def accuracy(self) -> float | None:
        """Return the share of assessed decisions that agree with AC."""
        total = self.detected + self.false_alerts + self.missed + self.in_range
        return (self.detected + self.in_range) / total if total else None

    @property
    def violation_f1(self) -> float | None:
        """Return positive-class F1 when either the reference or prediction has positives."""
        divisor = 2 * self.detected + self.false_alerts + self.missed
        return 2 * self.detected / divisor if divisor else None

    def score_summary(self) -> str:
        """Format the current operating point's accuracy and positive-class F1."""
        accuracy = "undefined (no assessed equipment)" if self.accuracy is None else f"{self.accuracy:.2%}"
        f1 = "undefined (no positive decisions)" if self.violation_f1 is None else f"{self.violation_f1:.3f}"
        return f"Accuracy {accuracy} · violation F1 {f1}"


def compare_alerts(predicted: pd.Series, actual: pd.Series) -> AlertComparison:
    """Compare aligned, assessed boolean decisions, honoring the study's monitoring mask."""
    if not predicted.index.equals(actual.index) or not predicted.isna().equals(actual.isna()):
        raise ValueError("GNN and AC flags must cover the same equipment and monitoring scope.")
    if not (pd.api.types.is_bool_dtype(predicted) and pd.api.types.is_bool_dtype(actual)):
        raise ValueError("GNN and AC flags must be boolean decisions.")
    keep = actual.notna()
    forecast, truth = predicted[keep], actual[keep]
    return AlertComparison(int((forecast & truth).sum()), int((forecast & ~truth).sum()),
                           int((~forecast & truth).sum()), int((~forecast & ~truth).sum()))
