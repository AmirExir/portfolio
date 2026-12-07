"""Predict both branch-terminal powers for one intact synthetic ACTIVSg2000 dispatch."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .activs_residual_data import TERMINAL_COLUMNS, loading_percent, scheduled_inputs, terminal_targets
from .activs_source import SOURCE_SHA256
from .activs_thermal_features import THERMAL_TARGET, ThermalStudyCase
from .activs_thermal_probe import solve
from .activs_thermal_residual import load_residual, predict_terminals
from .gnn_device import checked_device
from .model_artifact import load_package
from .output_files import new_output

NEGATIVE_LOSS_TOLERANCE_MW = 0.01


def _terminal_fields(prefix: str, pq: np.ndarray, ratings: np.ndarray) -> dict[str, np.ndarray]:
    """Express two signed P/Q pairs, terminal apparent powers and rate A loading."""
    loading = loading_percent(pq, ratings)
    return {
        **{f"{prefix}_{name}": pq[:, i] for i, name in enumerate(TERMINAL_COLUMNS)},
        f"{prefix}_s_from_mva": np.hypot(pq[:, 0], pq[:, 1]),
        f"{prefix}_s_to_mva": np.hypot(pq[:, 2], pq[:, 3]),
        f"{prefix}_active_loss_mw": pq[:, 0] + pq[:, 2],
        f"{prefix}_loading_percent": loading,
    }


def predict(model_path: Path, case_path: Path, seed: int, index: int, verify_ac: bool = False,
            *, device: str = "cpu") -> pd.DataFrame:
    """Return one row per source branch, with optional independently verified AC results."""
    backend = checked_device(device)
    payload = load_package(model_path)
    model, contract = load_residual(payload, device=str(backend))
    study = ThermalStudyCase(case_path)
    x, prior, net, p, record = scheduled_inputs(study, seed, index)
    rows = study.branches()
    ratings = rows.source_rate_a_mva.to_numpy()
    predicted = predict_terminals(model, x, study.edges, prior, ratings,
                                  branch_rows=rows.matpower_branch_row_1based.to_numpy())
    values = {**_terminal_fields("prior", prior, ratings), **_terminal_fields("predicted", predicted, ratings)}
    limit = THERMAL_TARGET["limit_percent"] + THERMAL_TARGET["tolerance_percentage_points"]
    cutoff = contract["validation_cutoff_percent"]
    scenario = f"intact-{index:06d}"
    membership = "unseen_group"
    if seed == contract["seed"]:
        membership = next((split for split, ids in contract["split_ids"].items() if scenario in ids), membership)
    rows = rows.assign(**values, case="activsg2000", condition="intact", seed=seed, scenario_index=index,
                       scheduled_total_demand_mw=record["demand_mw"], model_group_membership=membership,
                       dc_estimated_loading_percent=values["prior_loading_percent"],
                       dc_physical_alarm=values["prior_loading_percent"] > limit,
                       gnn_alarm=values["predicted_loading_percent"] > limit,
                       negative_loss_tolerance_mw=NEGATIVE_LOSS_TOLERANCE_MW,
                       gnn_negative_active_loss=values["predicted_active_loss_mw"] < -NEGATIVE_LOSS_TOLERANCE_MW,
                       physical_limit_percent=THERMAL_TARGET["limit_percent"],
                       physical_tolerance_pp=THERMAL_TARGET["tolerance_percentage_points"],
                       gnn_validation_cutoff_percent=cutoff,
                       gnn_validation_alarm=values["predicted_loading_percent"] >= cutoff,
                       gnn_device=str(backend), source_case_sha256=SOURCE_SHA256, model_sha256=sha256(payload).hexdigest(),
                       predictor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                       model_architecture=contract["architecture"], scored_at_utc=datetime.now(timezone.utc).isoformat())

    # Snapshot the predictions first. The nonlinear solve can mutate the working net and dispatch.
    if verify_ac:
        solve(net, study.units, p, record)
    status = record["status"] if verify_ac else "not_requested"
    rows["verification_status"] = status
    rows["reference_engine"] = f"pandapower {version('pandapower')}"
    if status == "accepted":
        actual = _terminal_fields("verified_ac", terminal_targets(study, net, record), ratings)
        rows = rows.assign(**actual, verified_ac_thermal_violation=actual["verified_ac_loading_percent"] > limit)
    else:
        for name in (*TERMINAL_COLUMNS, "s_from_mva", "s_to_mva", "active_loss_mw", "loading_percent"):
            rows[f"verified_ac_{name}"] = np.nan
        rows["verified_ac_thermal_violation"] = pd.array([pd.NA] * len(rows), dtype="boolean")
    return rows


def main() -> None:
    """Write the proposed dispatch and optional reference results to a new CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-case", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--verify-ac", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seed, args.index) < 0:
        parser.error("Seed and index must be nonnegative.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with new_output(args.output) as target:
        scored = predict(args.model, args.source_case, args.seed, args.index, args.verify_ac, device=args.device)
        scored.to_csv(target, index=False, float_format="%.17g")
    print(f"Saved {len(scored)} branches to {args.output}. AC reference {scored.verification_status.iloc[0]}.")


if __name__ == "__main__":
    main()
