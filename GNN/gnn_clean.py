"""
GNN Training for Power Grid Violation Detection
Supports both voltage (bus-level) and thermal (line-level) classification
"""
import json
from datetime import datetime, timezone
import torch_geometric
from pathlib import Path
from typing import Callable
import argparse
import random
from time import perf_counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GINConv, SAGEConv, TransformerConv
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


try:
    from .data_pipeline import load_csv_graphs, SOURCE_NOTE
    from .output_files import new_output
    from .entity_history import blend_scores, entity_keys, graph_scores, select_weight, training_history
except ImportError:
    from data_pipeline import load_csv_graphs, SOURCE_NOTE
    from output_files import new_output
    from entity_history import blend_scores, entity_keys, graph_scores, select_weight, training_history


def set_seed(s: int = 42) -> None:
    """Set random seeds for reproducibility"""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class NormalizedModel(nn.Module):
    """Store training-only normalization with the model for consistent inference."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(in_dim))
        self.register_buffer("feature_scale", torch.ones(in_dim))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Transform source feature values using training statistics."""
        return (x - self.feature_mean) / self.feature_scale


class GCN(NormalizedModel):
    """Graph Convolutional Network for node classification"""
    def __init__(self, in_dim, num_classes=2, hidden=64, dropout=0.4, use_relu=True):
        super().__init__(in_dim)
        self.g1 = GCNConv(in_dim, hidden)
        self.g2 = GCNConv(hidden, hidden)
        self.do = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)
        self.use_relu = use_relu
        
    def forward(self, x, edge_index):
        x = self.normalize(x)
        x = self.g1(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        x = self.g2(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        return self.head(x)


class GAT(NormalizedModel):
    """Graph Attention Network for node classification"""
    def __init__(self, in_dim, num_classes=2, hidden=64, dropout=0.4, use_relu=True):
        super().__init__(in_dim)
        self.g1 = GATConv(in_dim, hidden, heads=2, dropout=dropout)
        self.g2 = GATConv(hidden * 2, hidden, heads=1, dropout=dropout)
        self.do = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)
        self.use_relu = use_relu
        
    def forward(self, x, edge_index):
        x = self.normalize(x)
        x = self.g1(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        x = self.g2(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        return self.head(x)


class GIN(NormalizedModel):
    """Graph Isomorphism Network for node classification"""
    def __init__(self, in_dim, num_classes=2, hidden=64, dropout=0.4, use_relu=True):
        super().__init__(in_dim)
        nn1 = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        nn2 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.g1 = GINConv(nn1)
        self.g2 = GINConv(nn2)
        self.do = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)
        self.use_relu = use_relu
        
    def forward(self, x, edge_index):
        x = self.normalize(x)
        x = self.g1(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        x = self.g2(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        return self.head(x)


class GraphTransformer(NormalizedModel):
    """Graph Transformer for node classification"""
    def __init__(self, in_dim, num_classes=2, hidden=64, dropout=0.4, use_relu=True):
        super().__init__(in_dim)
        self.g1 = TransformerConv(in_dim, hidden, heads=2, dropout=dropout)
        self.g2 = TransformerConv(hidden * 2, hidden, heads=1, dropout=dropout)
        self.do = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)
        self.use_relu = use_relu
        
    def forward(self, x, edge_index):
        x = self.normalize(x)
        x = self.g1(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        x = self.g2(x, edge_index)
        if self.use_relu:
            x = torch.relu(x)
        x = self.do(x)
        return self.head(x)


class ResidualSAGE(NormalizedModel):
    """Learn separate local and neighboring signals while preserving local features."""

    def __init__(self, in_dim: int, num_classes: int = 2, hidden: int = 64,
                 dropout: float = 0.2, use_relu: bool = True) -> None:
        super().__init__(in_dim)
        self.local = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([SAGEConv(hidden, hidden), SAGEConv(hidden, hidden)])
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU() if use_relu else nn.Identity()
        self.head = nn.Linear(hidden + in_dim, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return class logits in source entity order."""
        features = self.normalize(x)
        hidden = self.activation(self.local(features))
        for layer in self.layers:
            update = self.activation(layer(hidden, edge_index))
            hidden = hidden + self.dropout(update)
        return self.head(torch.cat((features, hidden), dim=1))


ARCHITECTURES = {
    "gcn": GCN, "gat": GAT, "gin": GIN, "transformer": GraphTransformer,
    "residual": ResidualSAGE,
}


def split_scenarios(graph_list: list[Data], seed: int = 42) -> dict[str, list[int]]:
    """Partition complete scenario groups into approximately 60/20/20 percent."""
    groups: dict[str, list[int]] = {}
    scenario_groups: dict[str, str] = {}
    for index, graph in enumerate(graph_list):
        if not hasattr(graph, "scenario_id"):
            raise ValueError("Each graph needs a scenario_id; rebuild from CSV with data_pipeline")
        scenario = str(graph.scenario_id)
        group = str(getattr(graph, "split_group_id", scenario))
        if scenario_groups.setdefault(scenario, group) != group:
            raise ValueError(f"Scenario {scenario!r} has conflicting split groups.")
        groups.setdefault(group, []).append(index)
    if len(groups) < 5:
        raise ValueError("At least five distinct scenarios are required for train/validation/test evaluation")
    identifiers = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(identifiers))
    holdout_count = max(1, len(identifiers) // 5)
    assignments = {
        "test": order[:holdout_count],
        "validation": order[holdout_count:2 * holdout_count],
        "train": order[2 * holdout_count:],
    }
    return {name: [i for position in positions for i in groups[identifiers[position]]]
            for name, positions in assignments.items()}


def classification_metrics(truth: np.ndarray, prediction: np.ndarray, classes: int) -> dict:
    """Include all declared classes, supports, and confusion counts in evaluation."""
    labels = list(range(classes))
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "precision_weighted": float(precision_score(truth, prediction, labels=labels, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(truth, prediction, labels=labels, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(truth, prediction, labels=labels, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)),
        "per_class": classification_report(truth, prediction, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=labels).tolist(),
    }


def _monitored(graph: Data) -> torch.Tensor:
    """Select supervised entities while retaining every node for message passing."""
    mask = getattr(graph, "monitor_mask", None)
    if mask is None:
        return torch.ones(graph.num_nodes, dtype=torch.bool, device=graph.y.device)
    if mask.dtype != torch.bool or tuple(mask.shape) != (graph.num_nodes,) or not mask.any():
        raise ValueError("monitor_mask must be boolean and select at least one graph node.")
    return mask


def entity_majority_baseline(
    train: list[Data], test: list[Data], classes: int, *, model_predictions: np.ndarray | None = None,
) -> dict:
    """Predict the most frequent training class at each known case and entity key.

    A grid without a declared matching scope, or an unseen entity, uses the
    global training majority. Keys can pool corridor records when circuit IDs
    are unavailable. Ties use the lowest class ID.
    """
    counts, global_counts = training_history(train, classes)
    global_majority = int(global_counts.argmax())
    majority = {key: int(np.argmax(hist)) for key, hist in counts.items()}
    test_keys = [
        key for graph in test for key, selected in zip(entity_keys(graph), _monitored(graph).tolist())
        if selected
    ]
    predictions = np.array([majority.get(key, global_majority) for key in test_keys])
    truth = torch.cat([graph.y[_monitored(graph)] for graph in test]).cpu().numpy()
    matched = np.array([key in majority for key in test_keys])
    report = {
        "identity": getattr(train[0], "baseline_entity_kind", "declared case and entity key"),
        "matched_test_rows": int(matched.sum()),
        "total_test_rows": len(test_keys), "fallback_class": global_majority,
        **classification_metrics(truth, predictions, classes),
    }
    if model_predictions is not None:
        if model_predictions.shape != truth.shape:
            raise ValueError("Model predictions must align with test entities for the history comparison.")
        by_agreement = {}
        for name, subset in (("same_as_training_mode", matched & (predictions == truth)),
                             ("differs_from_training_mode", matched & (predictions != truth))):
            by_agreement[name] = {
                "support": int(subset.sum()),
                "model_accuracy": float((model_predictions[subset] == truth[subset]).mean()) if subset.any() else None,
            }
        report["matched_test_labels"] = by_agreement
    return report


def _validate_graphs(graph_list: list[Data]) -> tuple[int, int]:
    if not graph_list:
        raise ValueError("The graph dataset is empty")
    in_dim = graph_list[0].num_features
    classes = getattr(graph_list[0], "class_count", None)
    if not isinstance(classes, int) or classes < 2:
        raise ValueError("Graphs must declare class_count; rebuild from CSV with data_pipeline")
    source_manifest = getattr(graph_list[0], "study_manifest", None)
    feature_names = getattr(graph_list[0], "feature_names", None)
    source_hashes = getattr(graph_list[0], "source_hashes", None)
    graph_contract = getattr(graph_list[0], "graph_contract_id", None)
    for graph in graph_list:
        if getattr(graph, "study_manifest", None) != source_manifest:
            raise ValueError("Graphs must share one declared study manifest; do not mix traceable and unverified datasets.")
        if (getattr(graph, "graph_contract_id", None) != graph_contract
                or getattr(graph, "source_hashes", None) != source_hashes):
            raise ValueError("Graphs in one training report must share the graph construction contract and source digests.")
        if getattr(graph, "feature_names", None) != feature_names:
            raise ValueError("Graphs must preserve the same feature names and order.")
        if graph.x.ndim != 2 or graph.x.shape[0] == 0 or graph.num_features != in_dim:
            raise ValueError("Graphs need nonempty, consistent feature matrices")
        if not torch.isfinite(graph.x).all():
            raise ValueError("Graph features must be finite")
        if (graph.y.dtype != torch.long or graph.y.ndim != 1 or len(graph.y) != graph.num_nodes
                or (graph.y < 0).any() or (graph.y >= classes).any()):
            raise ValueError("Graph labels must be integer class IDs aligned with nodes")
        if getattr(graph, "class_count", None) != classes:
            raise ValueError("All graphs must use the same class schema")
        _monitored(graph)
        if (graph.edge_index.dtype != torch.long or graph.edge_index.ndim != 2
                or graph.edge_index.shape[0] != 2):
            raise ValueError("edge_index must have shape (2, edges) and integer dtype")
        if graph.edge_index.numel() and ((graph.edge_index < 0).any() or (graph.edge_index >= graph.num_nodes).any()):
            raise ValueError("Graph edge index references a missing node")
    return in_dim, classes


def _evaluate(model: nn.Module, loader: DataLoader, weights: torch.Tensor, device: str) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    loss_sum, denominator = 0.0, 0.0
    predictions, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            mask = _monitored(batch)
            logits = model(batch.x, batch.edge_index)[mask]
            target = batch.y[mask]
            loss_sum += F.cross_entropy(logits, target, weight=weights, reduction="sum").item()
            denominator += weights[target].sum().item()
            predictions.append(logits.argmax(dim=-1).cpu())
            labels.append(target.cpu())
    return loss_sum / denominator, torch.cat(labels).numpy(), torch.cat(predictions).numpy()


def _fit_candidate(
    model: NormalizedModel, train_loader: DataLoader, validation_loader: DataLoader,
    weights: torch.Tensor, device: str, epochs: int, lr: float, weight_decay: float,
    progress_callback: Callable[[int, int], None] | None,
) -> tuple[list[dict], int]:
    """Fit one candidate, restoring its best validation-loss checkpoint."""
    classes = weights.numel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        numerator, denominator = 0.0, 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            mask = _monitored(batch)
            logits = model(batch.x, batch.edge_index)[mask]
            target = batch.y[mask]
            loss = F.cross_entropy(logits, target, weight=weights)
            if not torch.isfinite(loss):
                raise ValueError("Training produced non-finite loss; inspect source features and learning rate")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_weight = weights[target].sum().item()
            numerator += loss.item() * batch_weight
            denominator += batch_weight
        val_loss, truth, predictions = _evaluate(model, validation_loader, weights, device)
        if not np.isfinite(val_loss):
            raise ValueError("Validation produced non-finite loss")
        metrics = classification_metrics(truth, predictions, classes)
        history.append({"epoch": epoch, "train_loss": numerator / denominator, "val_loss": val_loss,
                        "val_acc": metrics["accuracy"], "val_prec": metrics["precision_weighted"],
                        "val_rec": metrics["recall_weighted"], "val_f1": metrics["f1_weighted"],
                        "val_f1_macro": metrics["f1_macro"]})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if progress_callback is not None:
            progress_callback(epoch, epochs)
    model.load_state_dict(best_state)
    return history, best_epoch


def train_gnn_multi_graph(
    graph_list: list[Data], epochs: int = 100, lr: float = 1e-3,
    weight_decay: float = 5e-4, seed: int = 42, use_relu: bool = True,
    batch_size: int = 32, model_type: str = "gcn",
    progress_callback: Callable[[int, int], None] | None = None, *, entity_history: bool = False,
) -> tuple[nn.Module, pd.DataFrame]:
    """Select a checkpoint on validation scenarios and evaluate test scenarios once.

    Returns the existing (model, history) pair. history.attrs['evaluation'] stores
    held-out and majority-baseline metrics, split IDs, preprocessing, and settings.
    Models accept unscaled source features; normalization lives in model buffers.
    """
    if epochs < 1 or batch_size < 1 or not np.isfinite(lr) or lr <= 0 or not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("epochs/batch_size must be positive, lr positive, and weight_decay nonnegative")
    in_dim, classes = _validate_graphs(graph_list)
    splits = split_scenarios(graph_list, seed)
    # Keep reporting metadata out of PyG collation; do not modify source graphs.
    datasets = {name: [Data(x=graph_list[i].x, y=graph_list[i].y,
                           edge_index=graph_list[i].edge_index, monitor_mask=_monitored(graph_list[i])) for i in indices]
                for name, indices in splits.items()}
    loaders = {name: DataLoader(graphs, batch_size=batch_size, shuffle=name == "train")
               for name, graphs in datasets.items()}
    requested = model_type.lower()
    candidates = ["gcn", "residual"] if requested == "auto" else [requested]
    if any(name not in ARCHITECTURES for name in candidates):
        raise ValueError(f"Unknown model_type '{model_type}'")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_features = torch.cat([graph.x for graph in datasets["train"]])
    feature_mean = train_features.mean(dim=0)
    scale = train_features.std(dim=0, unbiased=False)
    feature_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    train_labels = torch.cat([graph.y[graph.monitor_mask] for graph in datasets["train"]])
    counts = torch.bincount(train_labels, minlength=classes)
    weights = (1.0 / counts.clamp_min(1).float()).to(device)
    fitted = {}
    validation = {}
    started = perf_counter()
    for index, name in enumerate(candidates):
        set_seed(seed)
        model = ARCHITECTURES[name](in_dim, num_classes=classes, use_relu=use_relu)
        model.feature_mean.copy_(feature_mean)
        model.feature_scale.copy_(feature_scale)
        model.to(device)
        def progress(epoch: int, total: int) -> None:
            if progress_callback is not None:
                progress_callback(index * total + epoch, len(candidates) * total)
        history, best_epoch = _fit_candidate(
            model, loaders["train"], loaders["validation"], weights, device,
            epochs, lr, weight_decay, progress,
        )
        fitted[name] = model, history, best_epoch
        validation[name] = history[best_epoch - 1]
    selected = min(candidates, key=lambda name: validation[name]["val_loss"])
    model, history, best_epoch = fitted[selected]
    if entity_history:
        train_graphs = [graph_list[i] for i in splits["train"]]
        priors, _ = training_history(train_graphs, classes)
        if not priors:
            raise ValueError("Equipment history requires stable case-scoped training identities.")
        weight, validation_weights = select_weight(model, [graph_list[i] for i in splits["validation"]], priors, classes)
        model.entity_history = {"weight": weight, "counts": priors}
    # Test inference starts only after all candidate and checkpoint decisions.
    test_loss, truth, predictions = _evaluate(model, loaders["test"], weights, device)
    test = {"loss": test_loss, **classification_metrics(truth, predictions, classes)}
    baseline_class = int(counts.argmax())
    evaluation = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_hashes": getattr(graph_list[0], "source_hashes", {}),
        "graph_contract_id": getattr(graph_list[0], "graph_contract_id", None),
        "study_manifest": getattr(graph_list[0], "study_manifest", None),
        "versions": {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__, "numpy": np.__version__},
        "best_epoch": best_epoch,
        "validation": history[best_epoch - 1],
        "candidate_validation": validation,
        "selection_metric": "minimum inverse-frequency-weighted validation cross entropy",
        "test": test,
        "majority_baseline": {"class": baseline_class, **classification_metrics(truth, np.full_like(truth, baseline_class), classes)},
        "entity_baseline": entity_majority_baseline(
            [graph_list[i] for i in splits["train"]],
            [graph_list[i] for i in splits["test"]], classes, model_predictions=predictions,
        ),
        "splits": {name: sorted({str(graph_list[i].scenario_id) for i in indices}) for name, indices in splits.items()},
        "split_groups": {name: sorted({str(getattr(graph_list[i], "split_group_id", graph_list[i].scenario_id)) for i in indices}) for name, indices in splits.items()},
        "feature_names": getattr(graph_list[0], "feature_names", []),
        "normalization": {"mean": model.feature_mean.cpu().tolist(), "scale": model.feature_scale.cpu().tolist(), "fit_split": "train"},
        "missing_training_classes": torch.where(counts == 0)[0].tolist(),
        "settings": {"model": selected, "requested_model": requested, "epochs": epochs, "lr": lr, "weight_decay": weight_decay,
                     "seed": seed, "batch_size": batch_size, "use_relu": use_relu},
        "execution": {"device": device, "torch_threads": torch.get_num_threads(),
                      "train_and_evaluate_seconds": perf_counter() - started},
        "source_limitations": getattr(graph_list[0], "source_note", SOURCE_NOTE),
    }
    if entity_history:
        test_graphs = [graph_list[i] for i in splits["test"]]
        blended = []
        for graph in test_graphs:
            scores, _ = blend_scores(graph, graph_scores(model, graph), priors, weight)
            blended.append(scores.argmax(axis=1)[_monitored(graph).cpu().numpy()])
        predicted = np.concatenate(blended)
        comparison = entity_majority_baseline(train_graphs, test_graphs, classes, model_predictions=predicted)
        evaluation["entity_history_blend"] = {
            "weight": weight, "validation_grid": validation_weights,
            "selection_metric": "maximum validation macro F1; smallest weight breaks ties",
            "fit_split": "train", "matched_test_rows": comparison["matched_test_rows"],
            "matched_test_labels": comparison["matched_test_labels"],
            "test": classification_metrics(truth, predicted, classes),
        }
    if requested == "auto":
        # The prespecified GCN reference uses the identical data and split.
        if selected == "gcn":
            evaluation["gcn_reference"] = test
        else:
            reference_loss, reference_truth, reference_pred = _evaluate(
                fitted["gcn"][0], loaders["test"], weights, device,
            )
            evaluation["gcn_reference"] = {
                "loss": reference_loss, **classification_metrics(reference_truth, reference_pred, classes),
            }
    history_frame = pd.DataFrame(history)
    history_frame.attrs["evaluation"] = evaluation
    return model, history_frame


def main() -> None:
    """Train from CSV and report validation-selected, held-out test metrics."""
    parser = argparse.ArgumentParser(description="Exploratory GNN classification with scenario holdouts")
    parser.add_argument("--mode", choices=["voltage", "thermal"], default="voltage")
    parser.add_argument("--model", choices=["auto", *sorted(ARCHITECTURES)], default="gcn")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_relu", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--legacy-demo", action="store_true",
                        help="Replay the original bundled directed-row representation and feature set")
    parser.add_argument("--entity-history", action="store_true", help="Blend equipment training history with GNN scores using validation weights")
    parser.add_argument("--save-model", type=Path, help="Export the selected checkpoint to a new .gmodel package")
    parser.add_argument("--report", type=Path, help="Write an evaluation JSON file at a new path")
    parser.add_argument("--require-traceable", action="store_true", help="Require raw study provenance, declared criteria and source hashes")
    args = parser.parse_args()
    if args.report and args.save_model and args.report.resolve() == args.save_model.resolve():
        parser.error("--report and --save-model must use distinct paths.")
    for destination in (args.report, args.save_model):
        if destination and destination.exists():
            parser.error(f"Output already exists: {destination}")
    graphs = load_csv_graphs(args.mode, args.data_dir, require_traceable=args.require_traceable, legacy_demo=args.legacy_demo)
    model, history = train_gnn_multi_graph(graphs, args.epochs, args.lr, args.weight_decay,
                                       args.seed, args.use_relu, args.batch_size, args.model, entity_history=args.entity_history)
    report = history.attrs["evaluation"]
    print(getattr(graphs[0], "source_note", SOURCE_NOTE))
    print(f"Best validation checkpoint: epoch {report['best_epoch']}")
    print(f"Held-out test accuracy: {report['test']['accuracy']:.2%}; macro F1: {report['test']['f1_macro']:.4f}")
    print(f"Training-majority baseline test accuracy: {report['majority_baseline']['accuracy']:.2%}; macro F1: {report['majority_baseline']['f1_macro']:.4f}")
    if args.entity_history:
        blend = report["entity_history_blend"]
        print(f"Validation-selected history weight {blend['weight']:.2f}; blended test macro F1 {blend['test']['f1_macro']:.4f}")
    if args.save_model:
        if __package__:
            from .model_artifact import package_model
        else:
            from model_artifact import package_model
        package = package_model(model, report, args.mode)
        with new_output(args.save_model) as output:
            output.write_bytes(package)
        print(f"Selected model package: {args.save_model}")
    if args.report:
        with new_output(args.report) as output:
            output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Evaluation report: {args.report}")


if __name__ == "__main__":
    main()
