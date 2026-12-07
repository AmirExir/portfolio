"""Predict public-feeder bus voltage or equipment thermal loading from a new dispatch."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .ac_benchmark import solve_operating_point, violation_mask
from .output_files import new_output
from .gnn_device import checked_device
from .public_feeder import CASES, apply_dispatch, input_graphs, load_public_feeder, sample_dispatch
from .residual_screen import FittedScreen, device_prediction, interval_flags, load_screen


def _forecast(screen: FittedScreen, meta: dict, graph: Data, dispatch_hash: str, device: torch.device) -> pd.DataFrame:
    mode = meta["mode"]
    scenario = graph.scenario_id
    source_split = next((key for key, ids in screen.report["splits"].items() if scenario in ids), "external")
    prediction = device_prediction(screen, graph, device)
    metric = "vm_pu" if mode == "voltage" else "loading_percent"
    output = pd.DataFrame({
        "scenario": scenario, "case": meta["case"], "entity_id": graph.entity_ids,
        "target": mode, "training_run_split": source_split, "gnn_device": str(next(screen.model.parameters()).device),
        f"radial_{metric}": graph.physics_estimate.numpy(), f"predicted_{metric}": prediction,
        "point_violation": violation_mask(mode, prediction),
        "review_band_intersects_violation": interval_flags(prediction, screen.radius, mode),
        "outside_physical_range": prediction <= 0 if mode == "voltage" else prediction < 0,
        "band_unbounded": screen.radius is None,
        f"band_radius_{'pu' if mode == 'voltage' else 'percentage_points'}": screen.radius,
        "input_kind": "supplied_device_MW_Mvar" if dispatch_hash else "seeded_benchmark_sample",
        "source_case_sha256": meta["source_case_sha256"],
        "calibration_population": "generated benchmark operating points",
        "calibration_applicability": ("unverified_custom_dispatch" if dispatch_hash
                                      else "generated_benchmark_population"),
        "model_sha256": meta["artifact_sha256"], "dispatch_csv_sha256": dispatch_hash,
        "predicted_at_utc": datetime.now(timezone.utc).isoformat(), "ac_verified": False,
    })
    output["pre_solve_requires_ac_review"] = (
        output.review_band_intersects_violation | output.outside_physical_range | bool(dispatch_hash)
    )
    output["requires_ac_review"] = output.pre_solve_requires_ac_review
    return output


def _verify(output: pd.DataFrame, mode: str, reference: np.ndarray) -> None:
    metric = "vm_pu" if mode == "voltage" else "loading_percent"
    output["ac_verified"] = True
    output[f"ac_{metric}"] = reference
    output["ac_violation"] = violation_mask(mode, reference)
    output["requires_ac_review"] = output.pre_solve_requires_ac_review | output.ac_violation
    output[f"error_{'pu' if mode == 'voltage' else 'percentage_points'}"] = output[f"predicted_{metric}"] - reference


def predict_operating_points(models: list[Path], case: str, *, seed: int | None = None,
                             scenario_index: int = 0, count: int = 1, dispatch_csv: Path | None = None,
                             verify_ac: bool = False, device: str = "cpu") -> Iterator[dict[str, pd.DataFrame]]:
    """Stream per-target predictions, sharing the case and at most one AC solve per dispatch."""
    backend = checked_device(device)
    if (seed is None) == (dispatch_csv is None) or count < 1 or (dispatch_csv is not None and (scenario_index or count != 1)):
        raise ValueError("Choose a seed and positive scenario count, or one complete dispatch CSV.")
    if not 1 <= len(models) <= 2:
        raise ValueError("Supply one or two checkpoints with distinct physical targets.")
    checkpoints = {}
    for path in models:
        screen, meta = load_screen(path)
        if case != meta["case"]:
            raise ValueError(f"This checkpoint was trained for {meta['case']}; requested case is {case}.")
        if meta["mode"] in checkpoints:
            raise ValueError("Each checkpoint in a batch must predict a distinct target.")
        checkpoints[meta["mode"]] = (screen, meta)
    feeder = load_public_feeder(case)
    if any(meta["source_case_sha256"] != feeder.source_hash for _, meta in checkpoints.values()):
        raise ValueError("Public source case SHA-256 differs from the model contract.")
    dispatch_hash = ""
    if dispatch_csv is not None:
        contents = dispatch_csv.read_bytes()
        dispatch_hash = hashlib.sha256(contents).hexdigest()
        apply_dispatch(feeder, pd.read_csv(BytesIO(contents)))
    for index in range(scenario_index, scenario_index + count):
        scenario = f"{case}-dispatch-{dispatch_hash}" if dispatch_hash else sample_dispatch(feeder, seed, index)["id"]
        graphs = input_graphs(feeder, scenario)
        output = {mode: _forecast(screen, meta, graphs[mode], dispatch_hash, backend)
                  for mode, (screen, meta) in checkpoints.items()}
        if verify_ac:
            vm, loading = solve_operating_point(feeder, scenario)
            for mode, frame in output.items():
                _verify(frame, mode, vm if mode == "voltage" else loading)
        yield output


def predict_feeder(model: Path, case: str, *, seed: int | None = None, scenario_index: int = 0,
                   dispatch_csv: Path | None = None, verify_ac: bool = False, device: str = "cpu") -> pd.DataFrame:
    """Score one public-case dispatch for the supplied model."""
    outputs = next(predict_operating_points([model], case, seed=seed, scenario_index=scenario_index,
                                            dispatch_csv=dispatch_csv, verify_ac=verify_ac, device=device))
    return next(iter(outputs.values()))


def main() -> None:
    """Write source-identified, unit-labelled predictions to a new CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, nargs="+", required=True, help="One or both case-specific physical checkpoints")
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    dispatch = parser.add_mutually_exclusive_group(required=True)
    dispatch.add_argument("--seed", type=int, help="Seed for a synthetic operating point")
    dispatch.add_argument("--dispatch-csv", type=Path, help="Complete entity_id,p_mw,q_mvar table")
    parser.add_argument("--scenario-index", type=int, default=0, help="Independent sample number for --seed")
    parser.add_argument("--count", type=int, default=1, help="Number of consecutive seeded operating points")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for PyTorch inference")
    parser.add_argument("--verify-ac", action="store_true", help="Independently solve and report this input's AC reference")
    parser.add_argument("--output", type=Path, required=True, help="New entity prediction CSV")
    args = parser.parse_args()
    try:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
        results = predict_operating_points(args.model, args.case, seed=args.seed, scenario_index=args.scenario_index,
                                           count=args.count, dispatch_csv=args.dispatch_csv, verify_ac=args.verify_ac)
        total = 0
        with new_output(args.output) as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
            for outputs in results:
                frame = pd.concat(outputs.values(), ignore_index=True)
                frame.to_csv(stream, index=False, header=total == 0)
                total += len(frame)
    except (OSError, ValueError, RuntimeError, ModuleNotFoundError) as exc:
        parser.exit(2, f"Prediction failed: {exc}\n")
    print(f"Wrote {total} entity predictions for {args.case} to {args.output}")


if __name__ == "__main__":
    main()
