"""Score one intact public ACTIVSg2000 schedule with physics and GNN thermal estimates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .activs_source import SOURCE_SHA256
from .activs_thermal_features import FEATURES, THERMAL_ARCHITECTURE, THERMAL_TARGET, ThermalStudyCase, code_hashes
from .activs_thermal_probe import solve
from .entity_history import graph_scores
from .gnn_clean import ResidualSAGE
from .ieee_benchmark import _features, _rated_thermal
from .model_artifact import load_package, read_state
from .output_files import new_output
from .gnn_device import checked_device


def restore_thermal(contract: dict) -> ResidualSAGE:
    """Validate the case, feature implementation, architecture and saved decision thresholds."""
    if (contract["architecture"] != THERMAL_ARCHITECTURE or contract["source_case_sha256"] != SOURCE_SHA256
            or contract["feature_names"] != FEATURES or contract["target"] != THERMAL_TARGET
            or contract["feature_and_training_code_sha256"] != code_hashes()):
        raise ValueError("Intact thermal checkpoint differs from the pinned case or feature implementation.")
    cutoff, dc = contract["validation_cutoff"], contract["dc_validation_cutoff_percent"]
    if (type(cutoff) not in (int, float) or not math.isfinite(cutoff) or not 0 <= cutoff <= 1
            or type(dc) not in (int, float) or not math.isfinite(dc) or dc <= 0):
        raise ValueError("Invalid thermal operating thresholds.")
    return ResidualSAGE(len(FEATURES))


def predict(model_path: Path, case_path: Path, seed: int, index: int, verify_ac: bool = False,
            *, device: str = "cpu") -> pd.DataFrame:
    """Score all 3,206 source branches, optionally checking the independently balanced AC solution."""
    backend = checked_device(device)
    payload = load_package(model_path)
    model, contract = read_state(payload, restore_thermal)
    if not (model.feature_scale > 0).all():
        raise ValueError("Checkpoint feature normalization must have positive scales.")
    study = ThermalStudyCase(case_path)
    graph, net, p, record = study.scheduled(seed, index)
    model.to(backend)
    gnn = graph_scores(model, graph)[:, 1]
    dc = graph.physics_loading.numpy()
    rows = study.branches()
    rows["case"] = "activsg2000"
    rows["gnn_device"] = str(next(model.parameters()).device)
    rows["condition"] = "intact"
    rows["seed"], rows["scenario_index"] = seed, index
    rows["scheduled_total_demand_mw"] = record["demand_mw"]
    rows["dc_estimated_loading_percent"] = dc
    rows["dc_physical_alarm"] = dc > 100 + THERMAL_TARGET["tolerance_percentage_points"]
    rows["dc_validation_cutoff_percent"] = contract["dc_validation_cutoff_percent"]
    rows["dc_validation_alarm"] = dc >= contract["dc_validation_cutoff_percent"]
    rows["uncalibrated_gnn_violation_score"] = gnn
    rows["gnn_validation_cutoff"] = contract["validation_cutoff"]
    rows["gnn_alarm"] = gnn >= contract["validation_cutoff"]
    member = "unseen_group"
    if seed == contract["seed"]:
        member = next((key for key, ids in contract["split_ids"].items() if graph.scenario_id in ids), member)
    rows["model_group_membership"] = member
    rows["source_case_sha256"], rows["model_sha256"] = SOURCE_SHA256, hashlib.sha256(payload).hexdigest()
    rows["scored_at_utc"] = datetime.now(timezone.utc).isoformat()
    rows["verification_status"] = "not_requested"
    # Leave engineering outputs empty without an accepted independent AC solve.
    rows["verified_ac_loading_percent"] = np.nan
    rows["verified_ac_thermal_violation"] = pd.array([pd.NA] * len(rows), dtype="boolean")
    if verify_ac:
        solve(net, study.units, p, record)
        rows["verification_status"] = record["status"]
        if record["status"] == "accepted":
            x = _features(net, record["system_load_scale"], False)[0]
            _, actual = _rated_thermal(net, x, study.a, study.b, "activsg2000")
            flags = actual > 100 + THERMAL_TARGET["tolerance_percentage_points"]
            if np.flatnonzero(flags).tolist() != record["positive_branch_indices"]:
                raise ValueError("Source-aligned AC branch labels disagree with the audited load flow.")
            rows["verified_ac_loading_percent"] = actual
            rows["verified_ac_thermal_violation"] = flags
    return rows


def main() -> None:
    """Write one intact scenario's branch predictions and verification status to a new CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-case", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--verify-ac", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.index, args.seed) < 0:
        parser.error("Scenario seed and index must be nonnegative.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with new_output(args.output) as target:
        result = predict(args.model, args.source_case, args.seed, args.index, args.verify_ac)
        result.to_csv(target, index=False, float_format="%.17g")
    print(f"Scored {len(result)} source branches. GNN flags {result.gnn_alarm.sum()}, "
          f"physical DC flags {result.dc_physical_alarm.sum()}, validated DC flags {result.dc_validation_alarm.sum()}, "
          f"AC verification {result.verification_status.iloc[0]}. Output {args.output}")


if __name__ == "__main__":
    main()
