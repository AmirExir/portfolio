"""Score new pre-study inputs or replay the exact source data of a demo model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data

if __package__:
    from .data_pipeline import load_csv_graphs
    from .model_artifact import load_package, read_model
    from .output_files import new_output
    from .entity_history import blend_scores, graph_scores
else:
    from data_pipeline import load_csv_graphs
    from model_artifact import load_package, read_model
    from output_files import new_output
    from entity_history import blend_scores, graph_scores


@torch.inference_mode()
def score_entities(model: nn.Module, graph: Data, mode: str) -> pd.DataFrame:
    """Score each source entity in order, exposing uncalibrated class scores."""
    if not torch.isfinite(graph.x).all():
        raise ValueError(f"Invalid input features for scenario {graph.scenario_id}.")
    scores = graph_scores(model, graph)
    history = getattr(model, "entity_history", None)
    if history is not None:
        gnn_class = scores.argmax(axis=1)
        scores, matched = blend_scores(graph, scores, history["counts"], history["weight"])
    frame = pd.DataFrame({
        "scenario": graph.scenario_id, "entity_id": graph.entity_ids, "mode": mode,
        "predicted_class": scores.argmax(axis=1),
    })
    for label in range(scores.shape[1]):
        frame[f"score_class_{label}"] = scores[:, label]
    if history is not None:
        frame["gnn_class_before_blend"] = gnn_class
        frame["history_changed_gnn_class"] = gnn_class != frame["predicted_class"]
        frame["equipment_history_matched"] = matched
        frame["history_weight_applied"] = matched.astype(float) * history["weight"]
    return frame


def predict_scenarios(model_path: Path, data_dir: Path) -> pd.DataFrame:
    """Return identified bus or active-branch class scores with input and model hashes."""
    package = load_package(model_path)
    model_hash = hashlib.sha256(package).hexdigest()
    model, contract = read_model(package)
    mode = contract["mode"]
    raw = contract["data_kind"] == "raw_physical"
    graphs = load_csv_graphs(mode, data_dir, prediction_inputs=raw,
                             legacy_demo=contract["graph_contract_id"] == "legacy_demo_v1")
    if graphs[0].graph_contract_id != contract["graph_contract_id"]:
        raise ValueError("Input graph construction differs from the selected model.")
    snapshot = graphs[0].source_hashes
    manifest = getattr(graphs[0], "study_manifest", None)
    if raw:
        if (manifest["units"] != contract["units"]
                or manifest["class_thresholds"][mode] != contract["class_thresholds"]
                or manifest["criteria_source"] != contract["criteria_source"]):
            raise ValueError("Input units or classification criteria differ from the selected model.")
        known = {tuple(values) for values in contract["training_conditions"]}
        for scenario, definition in manifest["scenarios"].items():
            declared = (definition["source_case_sha256"], definition["condition"], definition["rating_basis"])
            if declared not in known:
                raise ValueError(f"Unseen source case, study condition or rating basis for scenario {scenario}.")
    elif manifest or snapshot != contract["training_source_hashes"]:
        raise ValueError("A preprocessed model can only replay its exact training-source CSV snapshot.")
    result = []
    run_at = datetime.now(timezone.utc).isoformat()
    for graph in graphs:
        if graph.feature_names != contract["feature_names"]:
            raise ValueError(f"Feature names or order differ for scenario {graph.scenario_id}.")
        frame = score_entities(model, graph, mode)
        frame["input_kind"] = "pre_study_inputs" if raw else "source_snapshot_replay"
        frame["model_sha256"] = model_hash
        frame["input_manifest_sha256"] = manifest["manifest_sha256"] if raw else ""
        frame["edge_csv_sha256"] = snapshot["edge_scenarios.csv"]
        frame["bus_csv_sha256"] = snapshot.get("bus_scenarios.csv", "")
        frame["predicted_at_utc"] = run_at
        result.append(frame)
    return pd.concat(result, ignore_index=True)


def main() -> None:
    """Score one input directory and write a new CSV without replacing existing files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="A selected-model .gmodel package")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new CSV path")
    args = parser.parse_args()
    try:
        rows = predict_scenarios(args.model, args.data_dir)
        with new_output(args.output) as output:
            rows.to_csv(output, index=False)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Prediction failed: {exc}\n")
    print(f"Wrote {len(rows)} entity predictions from {rows.scenario.nunique()} scenarios to {args.output}")


if __name__ == "__main__":
    main()
