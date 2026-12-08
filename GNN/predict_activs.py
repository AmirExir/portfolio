"""Score an ACTIVSg2000 scheduled operating point with the fixed prior-voltage checkpoint."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .activs_model import TARGET, load_model
from .activs_source import load_activs, sample_group
from .base_voltage_study import reference_features
from .ieee_benchmark import SOLVER, _features, intact_reference, voltage_screen
from .output_files import new_output
from .gnn_device import checked_device


def decision(scores: np.ndarray, cutoff: float) -> np.ndarray:
    """Use the same inclusive positive-score boundary used during validation."""
    return scores >= cutoff


def voltage_scores(model: torch.nn.Module, base: Any, net: Any, scale: float, post: bool,
                   backend: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score a supplied schedule using the checkpoint's original intact reference and graph features."""
    vm_base, base_schedule = intact_reference(base)
    x, edges, _, _ = _features(net, scale, post)
    extra = reference_features(vm_base, base_schedule, x[:, [2, 3, 4]], post)
    features = torch.tensor(np.column_stack([x, extra]), dtype=torch.float32)
    with torch.inference_mode():
        scores = model(features.to(backend), edges.to(backend)).softmax(dim=1)[:, 1].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Classifier returned nonfinite voltage scores.")
    return scores, vm_base, x[:, 0]


def predict(model_path: Path, source_case: Path, seed: int, index: int, condition: str,
            verify_ac: bool = False, *, device: str = "cpu") -> pd.DataFrame:
    """Score eligible source buses from a known base and proposed schedules and topology."""
    if condition not in ("intact", "line-open") or min(seed, index) < 0:
        raise ValueError("Choose an intact or line-open condition and nonnegative seed and index.")
    backend = checked_device(device)
    model, contract = load_model(model_path)
    model.to(backend)
    base, conversion = load_activs(source_case)
    net, scale, outage = sample_group(base, conversion, seed, index)
    post = condition == "line-open"
    if post:
        net.line.at[outage, "in_service"] = False
    scores, vm_base, nominal_kv = voltage_scores(model, base, net, scale, post, backend)
    naive, monitored = voltage_screen(vm_base, nominal_kv, post)
    cutoff = contract["validation_cutoff"]
    split = "unseen_group"
    if seed == contract["training_seed"]:
        group = f"activsg2000-{index}"
        split = next((key for key, values in contract["training_groups"].items() if group in values), split)
    output = pd.DataFrame({
        "case": "activsg2000", "gnn_device": str(next(model.parameters()).device), "seed": seed, "scenario_index": index, "condition": condition,
        "opened_matpower_branch_row_1based": int(net.line.at[outage, "source_branch_row"]) + 1 if post else None,
        "source_bus_id": net.bus.index.to_numpy()[monitored], "nominal_kv": nominal_kv[monitored],
        "prior_intact_voltage_pu": vm_base[monitored], "unchanged_base_would_flag": naive[monitored],
        "lower_limit_pu": TARGET["post_opening_limits_pu" if post else "intact_limits_pu"][0],
        "upper_limit_pu": TARGET["intact_limits_pu"][1], "comparison_tolerance_pu": TARGET["comparison_tolerance_pu"],
        "uncalibrated_violation_score": scores[monitored], "validation_cutoff": cutoff,
        "predicted_voltage_violation": decision(scores[monitored], cutoff), "training_group_membership": split,
        "source_case_sha256": conversion["case_sha256"], "model_sha256": contract["artifact_sha256"],
        "scored_at_utc": datetime.now(timezone.utc).isoformat(), "verification_status": "not_requested",
    })
    if verify_ac:
        import pandapower as pp
        try:
            pp.runpp(net, **SOLVER)
        except pp.LoadflowNotConverged:
            output["verification_status"] = "nonconverged"
            return output
        actual = net.res_bus.loc[net.bus.index, "vm_pu"].to_numpy()
        if not net.converged or not np.isfinite(actual).all() or (actual <= 0).any():
            output["verification_status"] = "incomplete_voltage_solution"
            return output
        slack, limits = net.res_ext_grid.iloc[0], net.ext_grid.iloc[0]
        if not (limits.min_p_mw - 1e-6 <= slack.p_mw <= limits.max_p_mw + 1e-6
                and limits.min_q_mvar - 1e-6 <= slack.q_mvar <= limits.max_q_mvar + 1e-6):
            output["verification_status"] = "outside_slack_capability"
            return output
        actual_flags, _ = voltage_screen(actual, nominal_kv, post)
        output["verification_status"] = "solved_within_study_acceptance"
        output["verified_voltage_pu"] = actual[monitored]
        output["verified_voltage_violation"] = actual_flags[monitored]
    return output


def main() -> None:
    """Write source-identified predictions at a new CSV path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-case", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--condition", choices=("intact", "line-open"), default="intact")
    parser.add_argument("--verify-ac", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with new_output(args.output) as destination:
        rows = predict(args.model, args.source_case, args.seed, args.index, args.condition, args.verify_ac)
        rows.to_csv(destination, index=False, float_format="%.17g")
    print(f"Scored {len(rows)} eligible buses, {int(rows.predicted_voltage_violation.sum())} flagged, "
          f"verification {rows.verification_status.iloc[0]}. Output {args.output}")


if __name__ == "__main__":
    main()
