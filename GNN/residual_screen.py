"""Fit and evaluate a continuous correction to a pre-solve radial estimate."""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_mean_pool

from .ac_benchmark import CASES, LIMITS
from .gnn_clean import set_seed, split_scenarios
from .model_artifact import FORMAT_VERSION, load_package, pack_state, read_state
from .output_files import new_output
from .radial_features import BRANCH_FEATURES, BUS_FEATURES


class RadialCorrection(nn.Module):
    """Predict AC minus approximate state in units of the training residual scale."""

    def __init__(self, features: torch.Tensor, residual: torch.Tensor) -> None:
        super().__init__()
        scale = features.std(0, unbiased=False)
        self.register_buffer("mean", features.mean(0))
        self.register_buffer("scale", torch.where(scale > 1e-6, scale, 1.0))
        self.register_buffer("target_scale", residual.double().square().mean().sqrt().clamp_min(1e-7))
        self.embed = nn.Linear(features.size(1), 48)
        self.neighbors = SAGEConv(48, 48)
        self.output = nn.Linear(48, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.grid_context = nn.Linear(features.size(1), 48, bias=False)
        nn.init.zeros_(self.grid_context.weight)
        self.use_context = False

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        """Return the correction in physical target units."""
        normalized = (x - self.mean) / self.scale
        hidden = self.embed(normalized)
        if self.use_context:
            if batch is None:
                hidden = hidden + self.grid_context(normalized.mean(dim=0))
            else:
                hidden = hidden + self.grid_context(global_mean_pool(normalized, batch))[batch]
        hidden = hidden.relu()
        return self.output(hidden + self.neighbors(hidden, edge_index).relu()).ravel() * self.target_scale


def _sample(graph: Data) -> Data:
    """Restrict batches to input tensors, approximate state and AC reference."""
    estimate = graph.physics_estimate.reshape(-1)
    target = graph.physical_target.reshape(-1)
    if (estimate.shape != target.shape or target.numel() != graph.num_nodes
            or not all(torch.isfinite(t).all() for t in (estimate, target, graph.x))):
        raise ValueError("Physical targets, estimates and graph features must be finite and aligned")
    return Data(x=graph.x, edge_index=graph.edge_index, estimate=estimate, target=target)


def _corrected(model: RadialCorrection, graph: Data) -> torch.Tensor:
    return graph.estimate + model(graph.x, graph.edge_index, graph.batch)


def _review_radius(max_errors: list[float], coverage: float) -> float | None:
    """Split-conformal quantile of per-group maximum error in physical units."""
    if not 0 < coverage < 1 or not max_errors or not np.isfinite(max_errors).all():
        raise ValueError("Calibration requires finite group maxima and coverage between zero and one")
    rank = math.ceil((len(max_errors) + 1) * coverage)
    return float(np.partition(max_errors, rank - 1)[rank - 1]) if rank <= len(max_errors) else None


@dataclass
class FittedScreen:
    """Validation-selected correction with a separately calibrated scenario error band."""

    model: RadialCorrection
    feature_names: tuple[str, ...]
    radius: float | None
    report: dict
    local_reference: RadialCorrection | None = None


def save_screen(path: Path, screen: FittedScreen, case: str, mode: str, source_hash: str) -> None:
    """Publish a portable numeric correction with a case, feature, limit and calibration contract."""
    meta = {"format_version": FORMAT_VERSION, "architecture": "radial_correction_v1",
            "case": case, "mode": mode, "source_case_sha256": source_hash,
            "feature_names": list(screen.feature_names), "limits": LIMITS[mode], "radius": screen.radius,
            "training": screen.report, "use_grid_context": screen.model.use_context, "torch": str(torch.__version__)}
    _restore_architecture(meta)
    payload = pack_state(screen.model, meta)
    with new_output(path) as temp:
        temp.write_bytes(payload)


def _restore_architecture(meta: dict) -> RadialCorrection:
    mode = meta["mode"]
    names = BUS_FEATURES if mode == "voltage" else BRANCH_FEATURES
    radius = meta["radius"]
    if (meta.get("architecture") != "radial_correction_v1" or meta["case"] not in CASES
            or mode not in LIMITS or meta["limits"] != LIMITS[mode]
            or meta["feature_names"] != list(names)
            or not re.fullmatch(r"[a-f0-9]{64}", meta["source_case_sha256"])
            or not isinstance(meta["training"], dict)
            or type(meta["use_grid_context"]) is not bool
            or radius != meta["training"].get("radius")
            or (radius is not None and (type(radius) not in (int, float) or not math.isfinite(radius) or radius < 0))):
        raise ValueError("Invalid physical screen contract")
    model = RadialCorrection(torch.zeros((2, len(names))), torch.ones(2))
    model.use_context = meta["use_grid_context"]
    return model


def load_screen(path: Path) -> tuple[FittedScreen, dict]:
    """Read a bounds-checked public-case checkpoint and its operating contract."""
    payload = load_package(path)
    model, meta = read_state(payload, _restore_architecture)
    meta["artifact_sha256"] = hashlib.sha256(payload).hexdigest()
    if not (model.scale > 0).all() or not model.target_scale > 0:
        raise ValueError("Physical screen normalization scales must be positive")
    return FittedScreen(model, tuple(meta["feature_names"]), meta["radius"], meta["training"]), meta


def predict_values(screen: FittedScreen, x: torch.Tensor, edge_index: torch.Tensor,
                   physics_estimate: torch.Tensor, feature_names: list[str]) -> np.ndarray:
    """Predict AC voltage in pu or thermal utilization in percent using only pre-solve inputs."""
    if (tuple(feature_names) != screen.feature_names or x.ndim != 2
            or x.shape != (physics_estimate.numel(), len(feature_names)) or x.shape[0] == 0
            or x.dtype != torch.float32 or not torch.isfinite(x).all() or not torch.isfinite(physics_estimate).all()
            or edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.shape[0] != 2
            or (edge_index.numel() and ((edge_index < 0).any() or (edge_index >= len(x)).any()))):
        raise ValueError("Physical inference inputs must be finite, aligned and match the graph contract")
    with torch.inference_mode():
        values = physics_estimate.reshape(-1) + screen.model(x, edge_index)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite physical prediction")
    return values.cpu().numpy()


def device_prediction(screen: FittedScreen, graph: Data, device: torch.device) -> np.ndarray:
    """Run the float32 graph correction on the chosen backend; retain the float64 radial base."""
    baseline = graph.physics_estimate.cpu().numpy()
    if baseline.shape != (graph.x.shape[0],) or not np.isfinite(baseline).all():
        raise ValueError("The radial reference must be finite and match the graph equipment.")
    screen.model.to(device=device, dtype=torch.float32)
    x = graph.x.to(device)
    correction = predict_values(screen, x, graph.edge_index.to(device), torch.zeros_like(x[:, 0]), graph.feature_names)
    return baseline + correction


def fit_screen(graphs: list[Data], epochs: int, seed: int, batch_size: int = 16,
               coverage: float = 0.90) -> tuple[FittedScreen, list[Data]]:
    """Fit on training groups, select by validation MAE and calibrate on unused groups."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Positive epochs and batch size required")
    groups = split_scenarios(graphs, seed)
    def group_id(i: int) -> str:
        return str(getattr(graphs[i], "split_group_id", graphs[i].scenario_id))
    validation_groups = sorted({group_id(i) for i in groups["validation"]})
    if len(validation_groups) < 2:
        raise ValueError("At least two validation groups are needed to reserve separate calibration data")
    rng = np.random.default_rng(seed)
    rng.shuffle(validation_groups)
    calibrate = set(validation_groups[:len(validation_groups) // 2])
    groups["calibration"] = [i for i in groups["validation"] if group_id(i) in calibrate]
    groups["validation"] = [i for i in groups["validation"] if group_id(i) not in calibrate]
    feature_names = tuple(graphs[0].feature_names)
    if any(tuple(g.feature_names) != feature_names for g in graphs):
        raise ValueError("Residual training requires consistent feature names and order")
    train = [_sample(graphs[i]) for i in groups["train"]]
    validation = [_sample(graphs[i]) for i in groups["validation"]]
    set_seed(seed)
    model = RadialCorrection(torch.cat([g.x for g in train]),
                             torch.cat([g.target - g.estimate for g in train]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=batch_size)
    errors = torch.cat([(g.estimate - g.target).abs() for g in validation])
    best_mae, epoch_selected = float(errors.mean()), 0
    best = {k: v.clone() for k, v in model.state_dict().items()}
    history = [best_mae]
    # Then warm-start from the best local checkpoint and allow the graph-wide
    # operating point to condition the node embedding. Keep the first stage
    # when the added context fails to improve validation error.
    for epoch in range(1, 2 * epochs + 1):
        if epoch == epochs + 1:
            model.load_state_dict(best)
            local_reference = deepcopy(model).eval()
            model.use_context = True
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        model.train()
        for batch in loader:
            opt.zero_grad()
            residual = (batch.target - batch.estimate) / model.target_scale
            delta = model(batch.x, batch.edge_index, batch.batch) / model.target_scale
            loss = nn.functional.smooth_l1_loss(delta, residual.to(delta.dtype))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss in physical correction")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.inference_mode():
            mae = float(torch.cat([(_corrected(model, b) - b.target).abs() for b in val_loader]).mean())
        if not np.isfinite(mae):
            raise ValueError("Non-finite validation MAE in physical correction")
        history.append(mae)
        if mae < best_mae:
            best_mae, epoch_selected = mae, epoch
            best = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    model.use_context = epoch_selected > epochs
    model.eval()
    maxima = {}
    with torch.inference_mode():
        for i in groups["calibration"]:
            sample = _sample(graphs[i])
            error = float((_corrected(model, sample) - sample.target).abs().max())
            key = group_id(i)
            maxima[key] = max(maxima.get(key, 0.0), error)
    radius = _review_radius(list(maxima.values()), coverage)
    return FittedScreen(model, feature_names, radius, {
        "selected_epoch": epoch_selected, "validation_mae_by_epoch": history, "seed": seed,
        "epochs_per_stage": epochs, "batch_size": batch_size, "learning_rates": [0.002, 0.001], "weight_decay": 0.0001,
        "selection": "minimum validation MAE over radial-only, local GNN, then grid-conditioned GNN",
        "selected_grid_context": model.use_context,
        "feature_names": list(feature_names), "target_scale": float(model.target_scale),
        "feature_mean": model.mean.tolist(), "feature_scale": model.scale.tolist(),
        "splits": {k: [graphs[i].scenario_id for i in v] for k, v in groups.items()},
        "split_groups": {k: sorted({group_id(i) for i in v}) for k, v in groups.items()},
        "requested_group_coverage": coverage, "calibration_groups": len(maxima),
        "radius": radius, "radius_unbounded": radius is None,
    }, local_reference), [graphs[i] for i in groups["test"]]


def _limit_flags(low_est: np.ndarray, high_est: np.ndarray, mode: str) -> np.ndarray:
    if mode == "voltage":
        lower, upper = LIMITS[mode]
        return (low_est < lower) | (high_est > upper)
    if mode == "thermal":
        return high_est > LIMITS[mode][0]
    raise ValueError(f"Unknown benchmark target {mode}")


def interval_flags(values: np.ndarray, radius: float | None, mode: str) -> np.ndarray:
    """Flag every interval that could extend outside a benchmark limit."""
    if not np.isfinite(values).all() or (radius is not None and (not np.isfinite(radius) or radius < 0)):
        raise ValueError("Physical estimates and finite review radii must be valid")
    width = float("inf") if radius is None else radius
    return _limit_flags(values - width, values + width, mode)


def _flags(truth: np.ndarray, flagged: np.ndarray) -> dict:
    tp = int((truth & flagged).sum())
    fp = int((~truth & flagged).sum())
    fn = int((truth & ~flagged).sum())
    return {"positives": int(truth.sum()), "true_positives": tp, "false_negatives": fn,
            "false_positives": fp, "true_negatives": int((~truth & ~flagged).sum()),
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None}


def score_screen(screen: FittedScreen, graphs: list[Data], mode: str) -> dict:
    """Compare physical error, missed violations and calibration on held-out scenarios."""
    if not graphs or any(tuple(g.feature_names) != screen.feature_names for g in graphs):
        raise ValueError("Evaluation graphs must match the fitted feature contract")
    actual, raw, estimate, local, flags, worst = [], [], [], [], [], []
    with torch.inference_mode():
        for graph in graphs:
            sample = _sample(graph)
            pred = predict_values(screen, sample.x, sample.edge_index, sample.estimate, graph.feature_names)
            if screen.local_reference is not None:
                local.append(_corrected(screen.local_reference, sample).cpu().numpy())
            actual.append(sample.target.cpu().numpy())
            flags.append(graph.y.cpu().numpy().astype(bool))
            raw.append(sample.estimate.cpu().numpy())
            estimate.append(pred)
            worst.append(float(np.abs(pred - actual[-1]).max()))
    truth, positives, corrected = np.concatenate(actual), np.concatenate(flags), np.concatenate(estimate)
    scores = {}
    predictions = {"radial": np.concatenate(raw), "corrected": corrected}
    if local:
        predictions["local_gnn"] = np.concatenate(local)
    for name, pred in predictions.items():
        error = pred - truth
        scores[name] = {"mae": float(np.abs(error).mean()), "rmse": float(np.mean(error**2)**0.5),
                        "max_abs_error": float(np.abs(error).max()),
                        **_flags(positives, _limit_flags(pred, pred, mode))}
    radius = screen.radius if screen.radius is not None else float("inf")
    review = interval_flags(corrected, screen.radius, mode)
    return {"scenarios": len(graphs), "entities": len(truth), "unit": "pu" if mode == "voltage" else "% loading",
            **scores, "screen_with_review_band": {**_flags(positives, review),
                "fraction_flagged": float(review.mean()), "fraction_scenarios_inside_band": float(np.mean(np.array(worst) <= radius))}}
