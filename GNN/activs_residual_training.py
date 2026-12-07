"""Train terminal residual GraphSAGE on the exact accepted groups of the published thermal classifier."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.utils import scatter

from .activs_residual_data import FEATURE_NAMES, TERMINAL_COLUMNS, loading_percent
from .activs_residual_metrics import LIMIT_TOLERANCE, score_terminals
from .activs_source import SOURCE_SHA256
from .activs_thermal_features import THERMAL_TARGET, code_hashes
from .activs_thermal_residual import (ARCHITECTURE, BRANCH_COUNT, HIDDEN, TerminalResidualSAGE,
                                      branch_order_hash, source_hashes)
from .base_voltage_study import validation_cutoff
from .gnn_clean import set_seed
from .gnn_device import checked_device
from .model_artifact import FORMAT_VERSION, load_package, pack_state, read_state
from .output_files import new_output
from .predict_activs_thermal import restore_thermal

RIDGE_PENALTY = 1.0
BATCH = 8
LEARNING_RATE = 0.002


@dataclass
class Groups:
    """Aligned physical labels and scheduled features for one partition, in case branch order."""
    x: torch.Tensor
    prior: np.ndarray
    target: np.ndarray


def _arrays(path: Path, digest: str) -> dict[str, np.ndarray]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Numeric cache fingerprint mismatch for {path.name}.")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _groups(directory: Path, manifest: dict, split: str, rates: np.ndarray) -> Groups:
    rows = []
    for scenario in manifest["split_ids"][split]:
        values = _arrays(directory / f"{scenario}.npz", manifest["scenario_sha256"][scenario])
        x, prior, target = (values[k] for k in ("x", "prior", "target"))
        if (x.shape != (len(rates), len(FEATURE_NAMES)) or prior.shape != (len(rates), 4)
                or target.shape != prior.shape or not all(np.isfinite(a).all() for a in (x, prior, target))):
            raise ValueError(f"Invalid physical dimensions or nonfinite values in {scenario}.")
        rows.append((x, prior, target))
    x, prior, target = (np.stack(items) for items in zip(*rows, strict=True))
    return Groups(torch.from_numpy(x).float(), prior, target)


def _ridge(features: np.ndarray, residual: np.ndarray, per_branch: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fit intercept and ridge slopes on training-only design; penalty refers to standardized columns."""
    nrows, branches, dims = features.shape
    if not per_branch:
        features = features.reshape(nrows * branches, 1, dims)
        residual = residual.reshape(nrows * branches, 1, 4)
    coefs, biases = [], []
    for start in range(0, features.shape[1], 32):
        X = features[:, start:start + 32].transpose(1, 0, 2).astype(np.float64)
        Y = residual[:, start:start + 32].transpose(1, 0, 2).astype(np.float64)
        center, intercept = X.mean(axis=1), Y.mean(axis=1)
        X -= center[:, None]
        scale = np.sqrt((X * X).mean(axis=1))
        scale[scale < 1e-5] = 1.0
        X /= scale[:, None]
        gram = X.transpose(0, 2, 1) @ X
        gram += RIDGE_PENALTY * np.eye(dims)[None]
        slope = np.linalg.solve(gram, X.transpose(0, 2, 1) @ (Y - intercept[:, None])) / scale[..., None]
        coefs.append(slope.astype(np.float32))
        biases.append((intercept - np.einsum("nf,nfk->nk", center, slope)).astype(np.float32))
    return np.concatenate(coefs), np.concatenate(biases)


def _terminal_pp(pq: np.ndarray, rates: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((pq * (100 / rates[:, None])).astype(np.float32))


def _loading(pq: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(pq.reshape(*pq.shape[:-1], 2, 2), dim=-1).amax(dim=-1)


@dataclass
class Prepared:
    """Training tensors with a cached mean-neighbor aggregation on the fixed branch graph."""
    features: torch.Tensor
    neighbors: torch.Tensor
    prior: torch.Tensor
    target: torch.Tensor

    @classmethod
    def build(cls, groups: Groups, mean: torch.Tensor, scale: torch.Tensor, edges: torch.Tensor,
              rates: np.ndarray, device: torch.device) -> Prepared:
        """Cache the exact GraphSAGE input means once across epochs."""
        x = (groups.x - mean) / scale
        neighbors = torch.empty_like(x)
        for start in range(0, x.shape[0], BATCH):
            chunk = x[start:start+BATCH]
            neighbors[start:start+BATCH] = scatter(chunk[:, edges[0]], edges[1], dim=1,
                                                    dim_size=x.shape[1], reduce="mean")
        return cls(x.to(device), neighbors.to(device), _terminal_pp(groups.prior, rates).to(device),
                   _terminal_pp(groups.target, rates).to(device))


def _correction(model: TerminalResidualSAGE, data: Prepared, index: slice | torch.Tensor) -> torch.Tensor:
    """Apply SAGEConv's two fitted maps to cached neighbor means and root features."""
    x = data.features[index]
    neighborhood = model.convolution.lin_l(data.neighbors[index]) + model.convolution.lin_r(x)
    return model.graph_correction(x, neighborhood)


def _fit_candidate(train: Prepared, val: Prepared, mean: torch.Tensor, scale: torch.Tensor,
                   skip: tuple[np.ndarray, np.ndarray], seed: int, epochs: int,
                   label: str) -> tuple[TerminalResidualSAGE, list[float], int]:
    set_seed(seed)
    model = TerminalResidualSAGE(len(mean), len(skip[0]))
    model.feature_mean.copy_(mean)
    model.feature_scale.copy_(scale)
    model.skip_weights.copy_(torch.from_numpy(skip[0]))
    model.skip_bias.copy_(torch.from_numpy(skip[1]))
    device = train.features.device
    model.to(device)
    train_start = train.prior + model.affine(train.features)
    val_start = val.prior + model.affine(val.features)
    model.target_scale.copy_((train.target - train_start).square().mean(dim=(0, 1)).sqrt().clamp_min(0.03))
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    val_loading = _loading(val.target)
    baseline_mae = (_loading(val_start) - val_loading).abs().mean().item()
    history, best_value, best_state, best_epoch = [baseline_mae], baseline_mae, deepcopy(model.state_dict()), 0
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(train.features), generator=rng).split(BATCH):
            ids = ids.to(device)
            estimate = train_start[ids] + _correction(model, train, ids)
            target = train.target[ids]
            loss = F.smooth_l1_loss(estimate, target, beta=0.1)
            loss = loss + F.smooth_l1_loss(_loading(estimate), _loading(target), beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        with torch.inference_mode():
            model.eval()
            loading = torch.cat([_loading(val_start[s:s+BATCH] + _correction(model, val, slice(s, s+BATCH)))
                                 for s in range(0, len(val.features), BATCH)])
            value = (loading - val_loading).abs().mean().item()
        if not np.isfinite(value):
            raise ValueError("Nonfinite validation loading error.")
        history.append(value)
        if value < best_value:
            best_state, best_epoch, best_value = deepcopy(model.state_dict()), epoch, value
        if epoch == 1 or epoch % 5 == 0:
            print(f"{label}, epoch {epoch}/{epochs}, validation MAE {value:.5f} pp", flush=True)
        if epoch - best_epoch >= 10:
            break
    model.load_state_dict(best_state)
    return model.cpu().eval(), history, best_epoch


@torch.inference_mode()
def _predict(model: TerminalResidualSAGE, groups: Groups, edges: torch.Tensor, rates: np.ndarray) -> np.ndarray:
    correction = np.concatenate([model(groups.x[i:i+BATCH], edges).numpy() for i in range(0, len(groups.x), BATCH)])
    return groups.prior + correction * (rates[:, None] / 100)


def train(data: Path, classifier: Path, checkpoint: Path, report_path: Path, epochs: int, device: str) -> dict:
    """Freeze training normalization, validation-selected epoch/model and cutoffs before reading the test split."""
    started = time.perf_counter()
    if epochs < 1 or checkpoint.exists() or report_path.exists() or checkpoint.resolve() == report_path.resolve():
        raise ValueError("Use a positive epoch count and distinct new output files.")
    backend = checked_device(device)
    manifest_bytes = (data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    classifier_bytes = load_package(classifier)
    _, original = read_state(classifier_bytes, restore_thermal)
    replay_code = code_hashes()
    for name in ("activs_residual_data.py", "activs_residual_replay.py"):
        replay_code[name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    if (manifest["case_sha256"] != SOURCE_SHA256 or manifest["feature_names"] != list(FEATURE_NAMES)
            or manifest["terminal_columns"] != list(TERMINAL_COLUMNS) or manifest["target"] != THERMAL_TARGET
            or manifest.get("code_sha256") != replay_code
            or manifest["split_ids"] != original["split_ids"] or manifest["seed"] != original["seed"]
            or manifest["classifier_sha256"] != hashlib.sha256(classifier_bytes).hexdigest()):
        raise ValueError("Replay and original classifier must use the same source, partitions and operating points.")
    splits = manifest["split_ids"]
    ids = [i for s in splits.values() for i in s]
    if (set(splits) != {"train", "validation", "test"} or not all(splits.values())
            or len(ids) != len(set(ids)) or set(ids) != set(manifest["scenario_sha256"])):
        raise ValueError("Replay must contain complete disjoint partitions of the accepted groups.")
    network = _arrays(data / "network.npz", manifest["network_sha256"])
    rates, edges = network["rating_mva"], torch.from_numpy(network["edge_index"])
    if len(rates) != BRANCH_COUNT or (rates <= 0).any() or not np.isfinite(rates).all():
        raise ValueError("Invalid source Rate A data.")
    train_groups = _groups(data, manifest, "train", rates)
    val_groups = _groups(data, manifest, "validation", rates)
    mean = train_groups.x.mean(dim=(0, 1))
    scale = train_groups.x.std(dim=(0, 1), unbiased=False)
    scale[scale < 1e-5] = 1.0
    tr = Prepared.build(train_groups, mean, scale, edges, rates, backend)
    va = Prepared.build(val_groups, mean, scale, edges, rates, backend)
    features = tr.features.cpu().numpy()
    residual = (train_groups.target - train_groups.prior) * (100 / rates[:, None])
    print(f"Fitting on {len(train_groups.x)} training groups with {backend}.", flush=True)
    pooled = _ridge(features, residual, False)
    branch = _ridge(features, residual, True)
    zero = (np.zeros_like(pooled[0]), np.zeros_like(pooled[1]))
    models, histories, best_epochs = {}, {}, {}
    for name, weights in (("global_ridge", pooled), ("branch_ridge", branch)):
        reference = TerminalResidualSAGE(len(mean), len(weights[0]))
        reference.feature_mean.copy_(mean)
        reference.feature_scale.copy_(scale)
        reference.skip_weights.copy_(torch.from_numpy(weights[0]))
        reference.skip_bias.copy_(torch.from_numpy(weights[1]))
        models[name] = reference.eval()
    for name, weights in (("physics_sage", zero), ("branch_ridge_sage", branch)):
        model, losses, epoch = _fit_candidate(tr, va, mean, scale, weights, manifest["seed"], epochs, name)
        models[name], histories[name], best_epochs[name] = model, losses, epoch
    del train_groups, tr, va, residual, features
    chosen = min(histories, key=lambda name: min(histories[name]))
    val_truth = loading_percent(val_groups.target, rates) > 100 + LIMIT_TOLERANCE
    def estimated(method: str, groups: Groups) -> np.ndarray:
        return groups.prior if method == "dc" else _predict(models[method], groups, edges, rates)
    validation, cutoffs = {}, {}
    for method in ("dc", *models):
        predicted = estimated(method, val_groups)
        cutoff = validation_cutoff(val_truth.ravel(), loading_percent(predicted, rates).ravel())
        cutoffs[method] = cutoff
        validation[method] = score_terminals(val_groups.target, predicted, rates, cutoff)
    meta = dict(format_version=FORMAT_VERSION, architecture=ARCHITECTURE, case_sha256=SOURCE_SHA256,
                seed=manifest["seed"], feature_names=list(FEATURE_NAMES), terminal_columns=list(TERMINAL_COLUMNS),
                target=THERMAL_TARGET, branch_count=BRANCH_COUNT, split_ids=manifest["split_ids"],
                branch_order_sha256=branch_order_hash(network["branch_row"]),
                replay_code_sha256=replay_code, replay_versions=manifest["versions"],
                classifier_sha256=manifest["classifier_sha256"], confirmation_sha256=manifest["confirmation_sha256"],
                residual_initialization="branch_ridge" if chosen == "branch_ridge_sage" else "physics",
                best_epoch=best_epochs[chosen], validation_cutoff_percent=cutoffs[chosen],
                inference_code_sha256=source_hashes(), replay_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    payload = pack_state(models[chosen], meta)
    for path in (checkpoint, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with new_output(checkpoint) as tmp:
        tmp.write_bytes(payload)
    # The held-out groups enter the numerical comparison only after every fitted parameter and cutoff is frozen.
    test_groups = _groups(data, manifest, "test", rates)
    test = {method: score_terminals(test_groups.target, estimated(method, test_groups), rates, cutoff)
            for method, cutoff in cutoffs.items()}
    report = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), selected_model=chosen,
                  architecture=ARCHITECTURE, case_sha256=SOURCE_SHA256, classifier_sha256=manifest["classifier_sha256"],
                  checkpoint_sha256=hashlib.sha256(payload).hexdigest(), manifest_sha256=meta["replay_manifest_sha256"],
                  dataset_versions=manifest["versions"], confirmation_sha256=manifest["confirmation_sha256"],
                  seed=manifest["seed"], feature_names=list(FEATURE_NAMES), terminal_columns=list(TERMINAL_COLUMNS),
                  split_ids=manifest["split_ids"], validation=validation, test=test, validation_history_mae_pp=histories,
                  best_epochs=best_epochs, selection="Minimum validation branch loading MAE, including epoch zero.",
                  training=dict(epochs=epochs, batch_size=BATCH, width=HIDDEN, optimizer="AdamW",
                                learning_rate=LEARNING_RATE, weight_decay=1e-5, gradient_clip=5.0,
                                patience=10, ridge_penalty=RIDGE_PENALTY, smooth_l1_beta_pp=0.1,
                                objective="Signed terminal and maximum terminal loading smooth L1, equal weighting.",
                                target_scale="Train-only RMS signed terminal residual as percent of branch Rate A."),
                  device=str(backend), torch=str(torch.__version__), torch_threads=torch.get_num_threads(),
                  training_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  evaluation_code_sha256=hashlib.sha256(Path(__file__).with_name("activs_residual_metrics.py").read_bytes()).hexdigest(),
                  pre_solve_code_sha256=source_hashes(), elapsed_seconds=time.perf_counter() - started)
    with new_output(report_path) as tmp:
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Selected {chosen} at epoch {best_epochs[chosen]}. Wrote {report_path}.", flush=True)
    return report


def main() -> None:
    """Fit the models on a checked replay and write a new numeric checkpoint and report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--classifier", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    train(args.data, args.classifier, args.checkpoint, args.report, args.epochs, args.device)


if __name__ == "__main__":
    main()
