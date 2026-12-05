"""Paired voltage feature comparison with a reference solution available before each scenario."""
from __future__ import annotations

from time import perf_counter
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .entity_history import graph_scores
from .activs_model import save_model
from .gnn_clean import ResidualSAGE, _fit_candidate, classification_metrics, entity_majority_baseline, set_seed, split_scenarios

ADDITIONAL = ["intact_base_vm_pu", "base_above_lower_limit_pu", "upper_limit_above_base_pu",
              "change_in_scheduled_load_mw", "change_in_scheduled_load_mvar", "change_in_scheduled_gen_mw"]
MIN_VALIDATION_RECALL = 0.90


def reference_features(base_vm: np.ndarray, base_schedule: np.ndarray, sample: np.ndarray, post: bool) -> np.ndarray:
    """Use only an intact reference solution, planned schedules and studied condition."""
    if (base_schedule.shape != (len(base_vm), 3) or sample.shape != base_schedule.shape
            or not all(np.isfinite(a).all() for a in (base_vm, base_schedule, sample)) or (base_vm <= 0).any()):
        raise ValueError("Expected fixed positive reference voltages and aligned finite P/Q/P schedules.")
    lower = 0.90 if post else 0.95
    return np.column_stack((base_vm, base_vm - lower, 1.05 - base_vm, sample - base_schedule))


def validation_cutoff(truth: np.ndarray, scores: np.ndarray) -> float:
    """Maximize precision at the specified recall floor on validation, breaking ties toward recall."""
    if not np.isfinite(scores).all() or scores.shape != truth.shape or not (truth == 1).any():
        raise ValueError("The prespecified recall operating point needs finite scores and positive validation events.")
    p, r, t = precision_recall_curve(truth, scores)
    choices = np.flatnonzero(r[:-1] >= MIN_VALIDATION_RECALL)
    best = max(choices, key=lambda i: (p[i], r[i], t[i]))
    return float(t[best])


def _scores(model: ResidualSAGE, graphs: list[Data]) -> np.ndarray:
    return np.concatenate([graph_scores(model, g)[g.monitor_mask.numpy(), 1] for g in graphs])


def compare(graphs: list[Data], epochs: int, seed: int, model_path: Path | None = None) -> dict:
    """Fit both prespecified models, freeze both operating points, then score the holdout."""
    splits = split_scenarios(graphs, seed)
    y = {s: np.concatenate([graphs[i].y[graphs[i].monitor_mask].numpy() for i in ix])
         for s, ix in splits.items() if s != "test"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = (1 / torch.bincount(torch.as_tensor(y["train"]), minlength=2).float().clamp_min(1)).to(device)
    fitted = {}
    report = {"device": device, "torch_threads": torch.get_num_threads(), "seed": seed, "epochs": epochs,
              "batch_size": 8, "learning_rate": 0.001, "weight_decay": 0.0005,
              "validation_recall_floor": MIN_VALIDATION_RECALL,
              "selection": "Fixed residual GraphSAGE; minimum validation weighted cross entropy for each checkpoint. "
                           "Secondary cutoff maximizes validation precision at >=90% recall (ties: higher recall, higher cutoff).",
              "splits": {s: [graphs[i].scenario_id for i in ix] for s, ix in splits.items()},
              "split_groups": {s: sorted({graphs[i].split_group_id for i in ix}) for s, ix in splits.items()},
              "models": {}}
    for name in ("original", "base_context"):
        started = perf_counter()
        set_seed(seed)
        data = [Data(x=(g.x if name == "original" else torch.cat((g.x, g.reference_context), dim=1)),
                     y=g.y, edge_index=g.edge_index, monitor_mask=g.monitor_mask, scenario_id=g.scenario_id)
                for g in graphs]
        train, val = [[data[i] for i in splits[s]] for s in ("train", "validation")]
        x = torch.cat([g.x for g in train])
        model = ResidualSAGE(x.size(1), num_classes=2)
        model.feature_mean.copy_(x.mean(0))
        scale = x.std(0, unbiased=False)
        model.feature_scale.copy_(torch.where(scale > 0, scale, torch.ones_like(scale)))
        model.to(device)
        history, best = _fit_candidate(model, DataLoader(train, batch_size=8, shuffle=True),
                                       DataLoader(val, batch_size=8), weights, device, epochs, 0.001, 0.0005, None)
        val_scores = _scores(model, val)
        cutoff = validation_cutoff(y["validation"], val_scores)
        fitted[name] = model, data, cutoff
        report["models"][name] = {
            "features": graphs[0].feature_names + (ADDITIONAL if name == "base_context" else []),
            "training_mean": model.feature_mean.cpu().tolist(), "training_scale": model.feature_scale.cpu().tolist(),
            "best_epoch": best, "selected_validation_loss": history[best - 1]["val_loss"],
            "validation_cutoff": cutoff,
            "validation_operating_point": classification_metrics(y["validation"], val_scores >= cutoff, 2),
            "fit_seconds": perf_counter() - started,
        }
    # Both checkpoints and validation cutoffs above are now fixed. Only here read held-out outcomes.
    test = [graphs[i] for i in splits["test"]]
    truth = np.concatenate([g.y[g.monitor_mask].numpy() for g in test])
    post = np.concatenate([np.full(int(g.monitor_mask.sum()), g.scenario_id.endswith("-line-open")) for g in test])
    for name, (model, data, cutoff) in fitted.items():
        scores = _scores(model, [data[i] for i in splits["test"]])
        metrics = report["models"][name]
        fixed, adjusted = scores > 0.5, scores >= cutoff
        metrics["test_argmax"] = classification_metrics(truth, fixed, 2)
        metrics["test_validation_cutoff"] = classification_metrics(truth, adjusted, 2)
        metrics["test_by_condition"] = {
            condition: classification_metrics(truth[mask], adjusted[mask], 2)
            for condition, mask in (("intact", ~post), ("line_open", post)) if mask.any()
        }
    reference = np.concatenate([g.reference_alarm[g.monitor_mask].numpy() for g in test])
    report["unchanged_base_voltage"] = classification_metrics(truth, reference, 2)
    report["entity_history_baseline"] = entity_majority_baseline([graphs[i] for i in splits["train"]], test, 2)
    majority = int(np.bincount(y["train"]).argmax())
    report["global_training_mode"] = classification_metrics(truth, np.full_like(truth, majority), 2)
    if model_path is not None:
        report["checkpoint_sha256"] = save_model(model_path, fitted["base_context"][0],
                                                 report["models"]["base_context"], report)
    return report
