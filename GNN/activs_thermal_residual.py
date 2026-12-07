"""Physics-guided signed AC terminal regression on the fixed public ACTIVSg2000 branch graph."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import SAGEConv

from .activs_residual_data import FEATURE_NAMES, TERMINAL_COLUMNS
from .activs_source import SOURCE_SHA256
from .activs_thermal_features import THERMAL_TARGET
from .gnn_device import checked_device
from .model_artifact import load_package, read_state

ARCHITECTURE = "activsg2000_terminal_residual_sage_v1"
BRANCH_COUNT = 3206
HIDDEN = 32


def branch_order_hash(rows: np.ndarray) -> str:
    """Identify the ordered 1-based source branch rows used by entity-specific weights."""
    ids = np.asarray(rows)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or not np.array_equal(np.sort(ids), np.arange(1, ids.size + 1))):
        raise ValueError("Expected every 1-based source MATPOWER branch row exactly once.")
    return hashlib.sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest()


class TerminalResidualSAGE(nn.Module):
    """Correct four signed terminal flows in percentage points of the individual branch rating."""

    def __init__(self, features: int, affine_rows: int = 1) -> None:
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(features))
        self.register_buffer("feature_scale", torch.ones(features))
        self.register_buffer("target_scale", torch.ones(4))
        self.register_buffer("skip_weights", torch.zeros(affine_rows, features, 4))
        self.register_buffer("skip_bias", torch.zeros(affine_rows, 4))
        self.branch_order_sha256: str | None = None
        self.convolution = SAGEConv(features, HIDDEN)
        self.context = nn.Linear(features, HIDDEN, bias=False)
        self.hidden = nn.Linear(HIDDEN, HIDDEN)
        self.output = nn.Linear(HIDDEN, 4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feature transform fitted on training scenarios."""
        return (x - self.feature_mean) / self.feature_scale

    def affine(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fixed coefficients to normalized features, using source branch order."""
        return torch.einsum("...nf,nfk->...nk", x, self.skip_weights) + self.skip_bias

    def graph_correction(self, features: torch.Tensor, neighborhood: torch.Tensor) -> torch.Tensor:
        """Map the projected neighborhood and pooled context to four rating-normalized corrections."""
        projected = torch.relu(neighborhood + self.context(features.mean(dim=-2, keepdim=True)))
        hidden = projected + torch.relu(self.hidden(projected))
        return self.output(hidden) * self.target_scale

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return residuals in percent of branch MVA for one graph or a batch of identical topologies."""
        features = self.normalize(x)
        return self.affine(features) + self.graph_correction(features, self.convolution(features, edge_index))


def source_hashes() -> dict[str, str]:
    """Identify the implementation and fixed physics used to generate checkpoint features."""
    names = ("activs_thermal_residual.py", "activs_residual_data.py", "activs_thermal_features.py",
             "thermal_reference.py", "activs_source.py", "ieee_benchmark.py", "activs_thermal_probe.py")
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}


def _restore(contract: dict) -> TerminalResidualSAGE:
    mode = contract.get("residual_initialization")
    cutoff = contract.get("validation_cutoff_percent")
    partitions = contract.get("split_ids")
    if not isinstance(partitions, dict) or set(partitions) != {"train", "validation", "test"}:
        raise ValueError("Residual checkpoint lacks the three scenario partitions.")
    if not all(isinstance(group, list) and group for group in partitions.values()):
        raise ValueError("Invalid residual scenario partitions.")
    ids = [name for group in partitions.values() for name in group]
    if (not all(isinstance(name, str) and re.fullmatch(r"intact-[0-9]{6}", name) for name in ids)
            or len(ids) != len(set(ids)) or type(contract.get("seed")) is not int or contract["seed"] < 0):
        raise ValueError("Residual checkpoint has invalid or overlapping operating points.")
    if (contract.get("architecture") != ARCHITECTURE or contract.get("case_sha256") != SOURCE_SHA256
            or contract.get("branch_count") != BRANCH_COUNT or contract.get("feature_names") != list(FEATURE_NAMES)
            or contract.get("terminal_columns") != list(TERMINAL_COLUMNS) or contract.get("target") != THERMAL_TARGET
            or contract.get("inference_code_sha256") != source_hashes()
            or not isinstance(contract.get("branch_order_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", contract["branch_order_sha256"])
            or mode not in ("physics", "branch_ridge") or type(cutoff) not in (float, int)
            or not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("Residual checkpoint differs from the source case, feature version or thermal target.")
    model = TerminalResidualSAGE(len(FEATURE_NAMES), BRANCH_COUNT if mode == "branch_ridge" else 1)
    model.branch_order_sha256 = contract["branch_order_sha256"]
    return model


def load_residual(path: Path | bytes, device: str = "cpu") -> tuple[TerminalResidualSAGE, dict]:
    """Load only bounded numeric tensors for this registered source-specific architecture."""
    payload = path if isinstance(path, bytes) else load_package(path)
    model, contract = read_state(payload, _restore)
    if not (model.feature_scale > 0).all() or not (model.target_scale > 0).all():
        raise ValueError("Invalid residual model normalization.")
    return model.to(checked_device(device)), contract


@torch.inference_mode()
def predict_terminals(model: TerminalResidualSAGE, x: np.ndarray, edge_index: np.ndarray,
                      prior_pq: np.ndarray, rating_mva: np.ndarray, *, branch_rows: np.ndarray | None = None
                      ) -> np.ndarray:
    """Add a learned signed residual to the presolve terminal MW and Mvar in verified source order."""
    features = torch.as_tensor(x, dtype=torch.float32)
    edges = torch.as_tensor(edge_index)
    prior = np.asarray(prior_pq, dtype=np.float64)
    rates = np.asarray(rating_mva, dtype=np.float64)
    if model.branch_order_sha256 is not None and (
            branch_rows is None or len(branch_rows) != len(features)
            or branch_order_hash(branch_rows) != model.branch_order_sha256):
        raise ValueError("Source branch identities or ordering differ from the fitted checkpoint.")
    if (features.ndim != 2 or features.shape[1] != model.feature_mean.numel() or features.shape[0] < 1
            or edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.int64
            or (edges.numel() and (edges.min().item() < 0 or edges.max().item() >= len(features)))
            or model.skip_bias.shape[0] not in (1, len(features)) or prior.shape != (len(features), 4)
            or rates.shape != (len(features),) or not torch.isfinite(features).all()
            or not np.isfinite(prior).all() or not np.isfinite(rates).all() or (rates <= 0).any()):
        raise ValueError("Invalid branch graph, signed terminal priors or MVA ratings for residual inference.")
    device = model.feature_mean.device
    correction = model(features.to(device), edges.to(device)).cpu().numpy()
    result = prior + correction * (rates[:, None] / 100)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transmission terminal prediction.")
    return result
