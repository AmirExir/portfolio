"""Confirm intact synthetic-grid thermal screening on independently generated AC scenarios."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .activs_source import SOURCE_SHA256
from .activs_thermal_probe import summarize
from .activs_thermal_features import FEATURES, THERMAL_ARCHITECTURE, THERMAL_TARGET, ThermalStudyCase, code_hashes
from .base_voltage_study import validation_cutoff
from .entity_history import graph_scores
from .gnn_clean import ResidualSAGE, _fit_candidate, classification_metrics, set_seed, split_scenarios
from .model_artifact import FORMAT_VERSION, pack_state
from .output_files import new_output


def read_trials(paths: list[Path]) -> tuple[list[dict], dict]:
    """Verify complete independent groups, source and record identities across parallel shards."""
    records = []
    provenance = {}
    for path in paths:
        raw = path.read_bytes()
        result = json.loads(raw)
        if result["source"]["case_sha256"] != SOURCE_SHA256 or len(result["records"]) != result["groups"]:
            raise ValueError("Unexpected case hash or incomplete shard.")
        signature = {k: result[k] for k in ("seed", "software", "probe_source_sha256")}
        if provenance and provenance["generator"] != signature:
            raise ValueError("Shards used inconsistent generators, seeds or dependencies.")
        provenance.setdefault("generator", signature)
        provenance.setdefault("shards_sha256", {})[path.name] = hashlib.sha256(raw).hexdigest()
        records.extend(result["records"])
    records.sort(key=lambda r: r["index"])
    if not records or [r["index"] for r in records] != list(range(len(records))):
        raise ValueError("Requested records must start at zero and have no gaps or duplicates.")
    return records, provenance


def make_graphs(path: Path, records: list[dict], seed: int) -> list[Data]:
    """Replay initial schedules from RNG before any scenario AC solve; attach archived labels."""
    study = ThermalStudyCase(path)
    result = []
    for r in records:
        if r["status"] != "accepted":
            continue
        graph, _, _, replay = study.scheduled(seed, r["index"])
        if (abs(replay["demand_mw"] - r["demand_mw"]) > 1e-8
                or replay["system_load_scale"] != r["system_load_scale"]):
            raise ValueError("Operating-point replay disagrees with the AC record.")
        ix = np.array(r["positive_branch_indices"], dtype=int)
        if (len(np.unique(ix)) != r["thermal_flags"] or len(ix) != r["thermal_flags"]
                or np.any(ix < 0) or np.any(ix >= graph.num_nodes) or r["monitored_branches"] != graph.num_nodes):
            raise ValueError("Invalid source-ordered branch labels.")
        graph.y = torch.zeros(graph.num_nodes, dtype=torch.long)
        graph.y[ix] = 1
        result.append(graph)
    return result


def summarize_scores(truth: np.ndarray, scores: np.ndarray, flags: np.ndarray) -> dict:
    """Report branch-level rare-event support and independent group alarm counts."""
    if not (scores.shape == truth.shape == flags.shape and truth.ndim == 2 and np.isfinite(scores).all()):
        raise ValueError("Expected aligned finite branch scores for each group.")
    correct = (truth == 1) & flags
    return {**classification_metrics(truth.ravel(), flags.ravel(), 2),
            "average_precision": (float(average_precision_score(truth.ravel(), scores.ravel()))
                                  if truth.any() else None),
            "positive_groups": int(np.any(truth, axis=1).sum()),
            "positive_groups_with_at_least_one_correct_branch": int(np.any(correct, axis=1).sum()),
            "negative_groups_with_any_false_alarm": int((~np.any(truth, axis=1) & np.any(flags, axis=1)).sum()),
            "distinct_overloaded_branches": int(np.any(truth, axis=0).sum())}


def compare(graphs: list[Data], seed: int, epochs: int, checkpoint: Path) -> dict:
    """Fit one model on train, freeze operating cutoffs on validation, then evaluate test once."""
    idx = split_scenarios(graphs, seed)
    split = {k: [graphs[i] for i in ix] for k, ix in idx.items()}
    train, val = split["train"], split["validation"]
    train_y = np.stack([g.y.numpy() for g in train])
    val_y = np.stack([g.y.numpy() for g in val])
    if not train_y.any() or not val_y.any():
        raise ValueError("Training and validation both require genuine overload examples.")
    history = train_y.mean(axis=0)
    history_cutoff = validation_cutoff(val_y.ravel(), np.tile(history, len(val)))
    dc_val = np.stack([g.physics_loading.numpy() for g in val])
    dc_cutoff = validation_cutoff(val_y.ravel(), dc_val.ravel())
    set_seed(seed)
    x = torch.cat([g.x for g in train])
    model = ResidualSAGE(x.size(1))
    model.feature_mean.copy_(x.mean(0))
    scale = x.std(0, unbiased=False)
    model.feature_scale.copy_(torch.where(scale > 0, scale, torch.ones_like(scale)))
    del x
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    weights = 1 / torch.tensor(np.bincount(train_y.ravel(), minlength=2), dtype=torch.float32, device=device).clamp_min(1)
    def progress(epoch: int, total: int) -> None:
        if epoch == 1 or epoch % 5 == 0 or epoch == total:
            print(f"Completed thermal epoch {epoch}/{total}.", flush=True)

    run, best = _fit_candidate(model, DataLoader(train, batch_size=8, shuffle=True),
                              DataLoader(val, batch_size=8), weights, device, epochs, 0.001, 0.0005, progress)
    v = np.stack([graph_scores(model, g)[:, 1] for g in val])
    cutoff = validation_cutoff(val_y.ravel(), v.ravel())
    split_ids = {k: [g.scenario_id for g in group] for k, group in split.items()}
    code = code_hashes()
    meta = dict(format_version=FORMAT_VERSION, architecture=THERMAL_ARCHITECTURE,
                source_case_sha256=SOURCE_SHA256, feature_names=FEATURES, feature_and_training_code_sha256=code,
                target=THERMAL_TARGET, validation_cutoff=cutoff, dc_validation_cutoff_percent=dc_cutoff,
                split_ids=split_ids, seed=seed, epochs=epochs, best_epoch=best)
    payload = pack_state(model, meta)
    with new_output(checkpoint) as tmp:
        tmp.write_bytes(payload)
    test = split["test"]
    truth = np.stack([g.y.numpy() for g in test])
    scores = np.stack([graph_scores(model, g)[:, 1] for g in test])
    dc = np.stack([g.physics_loading.numpy() for g in test])
    train_prior = np.broadcast_to(history, truth.shape)
    return dict(seed=seed, architecture=meta["architecture"], feature_names=FEATURES,
                split_ids=split_ids, torch=str(torch.__version__), device=device, torch_threads=torch.get_num_threads(),
                epochs=epochs, best_epoch=best, batch_size=8, learning_rate=0.001, weight_decay=0.0005,
                history=run, recall_floor_validation=0.90, validation_cutoffs=dict(gnn=cutoff, dc_percent=dc_cutoff,
                training_history_frequency=history_cutoff), validation_gnn=summarize_scores(val_y,v,v>=cutoff),
                split_support={name: dict(groups=len(ys), branch_observations=int(ys.size), positives=int(ys.sum()),
                                          positive_groups=int(ys.any(axis=1).sum()),
                                          distinct_overloaded_branches=int(ys.any(axis=0).sum()))
                               for name,ys in (("train",train_y),("validation",val_y),("test",truth))},
                test={"gnn_validation_cutoff":summarize_scores(truth,scores,scores>=cutoff),
                      "gnn_argmax":summarize_scores(truth,scores,scores>0.5),
                      "dc_physical_cutoff":summarize_scores(truth,dc,dc>100+1e-8),
                      "dc_validation_cutoff":summarize_scores(truth,dc,dc>=dc_cutoff),
                      "training_branch_majority":summarize_scores(truth,train_prior,train_prior>0.5),
                      "training_branch_frequency_validation_cutoff":summarize_scores(
                          truth,train_prior,train_prior>=history_cutoff)},
                checkpoint_sha256=hashlib.sha256(payload).hexdigest(), feature_and_training_code_sha256=code)


def main() -> None:
    """Read AC study shards, fit one prespecified model and record conditional screening performance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-file", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive.")
    if args.output.exists() or args.checkpoint.exists():
        parser.error("Use new report and checkpoint paths.")
    for output in (args.output, args.checkpoint):
        output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    records, provenance = read_trials(args.shards)
    seed = provenance["generator"]["seed"]
    print("Rebuilding initial scheduled features for accepted AC groups.", flush=True)
    graphs = make_graphs(args.case_file, records, seed)
    print(f"Fitting fixed thermal residual model across {len(graphs)} accepted groups.", flush=True)
    comparison = compare(graphs, seed, args.epochs, args.checkpoint)
    report = dict(executed_at=datetime.now(timezone.utc).isoformat(), case_sha256=SOURCE_SHA256,
                  provenance=provenance, group_generator_summary=summarize(records), evaluation=comparison,
                  elapsed_feature_training_seconds=time.perf_counter()-started, records=records)
    with new_output(args.output) as tmp:
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Wrote thermal evaluation to {args.output}", flush=True)


if __name__ == "__main__":
    main()
