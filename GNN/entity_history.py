"""Combine a graph classifier with training-only, case-scoped equipment history."""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch_geometric.data import Data

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def entity_keys(graph: Data) -> list[str | None]:
    """Return case-scoped identifiers aligned with every graph node."""
    scope = getattr(graph, "baseline_entity_scope", None)
    keys = getattr(graph, "baseline_entity_keys", None)
    if not scope or keys is None:
        return [None] * graph.num_nodes
    if len(keys) != graph.num_nodes:
        raise ValueError("Entity baseline keys must align with graph nodes.")
    return [json.dumps([scope, key], separators=(",", ":")) if key is not None else None for key in keys]


def training_history(train: list[Data], classes: int) -> tuple[dict[str, list[int]], np.ndarray]:
    """Count supervised training outcomes by scoped identity and over the training set."""
    counts = {}
    global_counts = np.zeros(classes, dtype=np.int64)
    for graph in train:
        keys = entity_keys(graph)
        mask = getattr(graph, "monitor_mask", None)
        indices = range(graph.num_nodes) if mask is None else torch.where(mask)[0].tolist()
        for index in indices:
            key, label = keys[index], int(graph.y[index])
            global_counts[label] += 1
            if key is not None:
                if key not in counts:
                    counts[key] = [0] * classes
                counts[key][label] += 1
    return counts, global_counts


def blend_scores(graph: Data, scores: np.ndarray, counts: dict[str, list[int]], weight: float) -> tuple[np.ndarray, np.ndarray]:
    """Blend empirical training frequencies for matched identities and preserve unseen rows."""
    mixed = scores.copy()
    matched = np.zeros(graph.num_nodes, dtype=bool)
    for index, key in enumerate(entity_keys(graph)):
        if key in counts:
            prior = np.asarray(counts[key], dtype=float)
            mixed[index] = (1 - weight) * scores[index] + weight * (prior / prior.sum())
            matched[index] = True
    return mixed, matched


@torch.inference_mode()
def graph_scores(model: nn.Module, graph: Data) -> np.ndarray:
    """Compute the GNN's softmax in source order on its current device."""
    device = next(model.parameters()).device
    model.eval()
    logits = model(graph.x.to(device), graph.edge_index.to(device))
    scores = logits.softmax(dim=1).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores in scenario {graph.scenario_id}.")
    return scores


def select_weight(model: nn.Module, validation: list[Data], counts: dict[str, list[int]], classes: int) -> tuple[float, list[dict]]:
    """Select the highest validation macro F1, breaking ties toward the unblended model."""
    parts = []
    for graph in validation:
        gnn = graph_scores(model, graph)
        prior, _ = blend_scores(graph, gnn, counts, 1.0)
        mask = getattr(graph, "monitor_mask", None)
        keep = slice(None) if mask is None else mask.cpu().numpy()
        parts.append((gnn[keep], prior[keep], graph.y.cpu().numpy()[keep]))
    gnn, priors, truth = [np.concatenate(column) for column in zip(*parts)]
    candidates = []
    for weight in WEIGHTS:
        pred = ((1 - weight) * gnn + weight * priors).argmax(axis=1)
        macro_f1 = float(f1_score(truth, pred, labels=list(range(classes)), average="macro", zero_division=0))
        candidates.append({"history_weight": weight, "validation_macro_f1": macro_f1})
    return max(candidates, key=lambda row: row["validation_macro_f1"])["history_weight"], candidates
