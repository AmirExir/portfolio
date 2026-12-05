"""Read saved transmission and transient studies for the results browser."""
from __future__ import annotations

from collections import Counter
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


def _test_counts(metrics: dict) -> dict:
    matrix = np.asarray(metrics["confusion_matrix"])
    if matrix.shape != (2, 2) or not np.issubdtype(matrix.dtype, np.integer) or (matrix < 0).any():
        raise ValueError("Invalid binary test confusion matrix.")
    tn, fp, fn, tp = map(int, matrix.ravel())
    return {"True positives": tp, "False positives": fp, "False negatives": fn,
            "Actual positives": tp + fn, "Test entities": tn + fp + fn + tp,
            "Precision": tp / (tp + fp) if tp + fp else None,
            "Recall": tp / (tp + fn) if tp + fn else None}


def checkpoint_voltage_evaluation(report: dict, case_hash: str, model_hash: str) -> dict:
    """Read the held-out operating point for the exact deployed transmission classifier."""
    comparison = report["reference_voltage_comparison"]
    if (report["case"] != "activsg2000" or report["case_sha256"] != case_hash
            or comparison["checkpoint_sha256"] != model_hash):
        raise ValueError("The evaluation belongs to a different case or model checkpoint.")
    selected = comparison["models"]["base_context"]
    return {**_test_counts(selected["test_validation_cutoff"]),
            "Test cases": len(comparison["splits"]["test"]),
            "Test groups": len(comparison["split_groups"]["test"])}


def intact_thermal_table(evaluation: dict) -> pd.DataFrame:
    """Return model and engineering baselines on identical rated test branches."""
    methods = {"gnn_validation_cutoff": "GNN · validation cutoff", "gnn_argmax": "GNN · highest class score",
               "dc_physical_cutoff": "DC approximation · 100% rating", "dc_validation_cutoff": "DC approximation · validation cutoff",
               "training_branch_majority": "Branch training majority",
               "training_branch_frequency_validation_cutoff": "Branch training frequency · validation cutoff"}
    rows = []
    for key, label in methods.items():
        metrics = evaluation["test"][key]
        counts = _test_counts(metrics)
        if counts["Test entities"] != evaluation["split_support"]["test"]["branch_observations"]:
            raise ValueError("Thermal evaluation counts disagree with test support.")
        rows.append({"Method": label, **counts, "Average precision": metrics["average_precision"],
                     "Positive groups with a correct detection": metrics["positive_groups_with_at_least_one_correct_branch"]})
    return pd.DataFrame(rows)


def chronological_table(report: dict, target: str, period: str) -> pd.DataFrame:
    """Show point prediction and review-band results without combining voltage and loading units."""
    block = report["results"][target][period]
    rows = []
    for key, name in (("gnn_point", "GNN point prediction"), ("radial", "Radial approximation"),
                      ("gnn_review_band", "GNN review band")):
        counts = block["screens"][key]
        tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
        if min(tp, fp, fn) < 0 or tp + fn != block["positive_entities"] or tp + fp + fn > block["entities"]:
            raise ValueError("Hourly alarm counts disagree with the number of AC observations.")
        rows.append({"Method": name, "True positives": tp, "False positives": fp, "False negatives": fn,
                     "Precision": counts["precision"], "Recall": counts["recall"],
                     f"MAE ({report['error_units'][target]})": counts.get("mae")})
    return pd.DataFrame(rows)


def transmission_tables(report: dict) -> tuple[int, int, pd.DataFrame, pd.DataFrame, list[str]]:
    """Count recorded attempts and summarize each held-out binary classification task."""
    scenarios = report["scenarios"]
    if not isinstance(scenarios, list) or any(not isinstance(row.get("status"), str) for row in scenarios):
        raise ValueError("Expected a status for every attempted operating scenario.")
    rejected = Counter(row["status"] for row in scenarios if row["status"] != "solved")
    reasons = pd.DataFrame([{"Reason": name.replace("_", " "), "Attempts": count}
                            for name, count in rejected.most_common()])
    metrics, missing = [], []
    evaluations = report["evaluations"]
    comparison = report.get("reference_voltage_comparison")
    if not evaluations and not comparison:
        raise ValueError("No saved transmission evaluations or reference-voltage comparison.")
    for mode, result in evaluations.items():
        if "test" not in result:
            missing.append(f"{mode.title()} — {result['status']} ({result['eligible_groups']} eligible groups).")
            continue
        metrics.append({"Output": mode.title(), "Model": result["settings"]["model"],
                        "Test groups": len(result["split_groups"]["test"]), **_test_counts(result["test"])})
    if comparison:
        groups = len(comparison["split_groups"]["test"])
        for key, label in (("original", "Original features"), ("base_context", "Base-context features")):
            model = comparison["models"][key]
            metrics.append({"Output": "Voltage", "Model": label, "Test groups": groups,
                            "Validation cutoff": model["validation_cutoff"], **_test_counts(model["test_validation_cutoff"])})
        metrics.append({"Output": "Voltage", "Model": "Unchanged base voltage", "Test groups": groups,
                        **_test_counts(comparison["unchanged_base_voltage"])})
    return len(scenarios) - sum(rejected.values()), len(scenarios), reasons, pd.DataFrame(metrics), missing


def voltage_trace(path: Path, report: dict) -> pd.DataFrame:
    """Verify the trace bytes and return aligned voltage measurements for eligible buses."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["trace_csv_sha256"]:
        raise ValueError("The trace SHA-256 differs from the selected dynamic report.")
    frame = pd.read_csv(BytesIO(raw))
    cols = {f"bus_{row['bus']}_vm_pu": f"Bus {row['bus']}" for row in report["recovery"]}
    if not {"time_s", *cols} <= set(frame.columns):
        raise ValueError("The trace is missing time or monitored bus columns.")
    frame = frame[["time_s", *cols]].rename(columns=cols).set_index("time_s")
    if (len(frame) != report["simulation"]["number_of_samples"] or not np.isfinite(frame.index).all()
            or not np.isfinite(frame.to_numpy(dtype=float)).all()
            or (np.diff(frame.index.to_numpy(dtype=float)) <= 0).any()):
        raise ValueError("Trace time, sample count or voltage values are invalid.")
    return frame
