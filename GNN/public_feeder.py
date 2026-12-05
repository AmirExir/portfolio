"""Public radial case loading and label-free operating inputs for benchmark and scoring."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .radial_features import BRANCH_FEATURES, BUS_FEATURES, RadialGrid, build_radial_grid, operating_features

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet

CASES = {"mv_oberrhein": "mv_oberrhein_substations.json", "mv_oberrhein_mv": "mv_oberrhein.json",
         "cigre_mv": "cigre_networks.py"}
FEATURE_NAMES = {"voltage": BUS_FEATURES, "thermal": BRANCH_FEATURES}


@dataclass
class PublicFeeder:
    """Local writable case with unmodified source schedules retained for independent samples."""

    name: str
    net: pandapowerNet
    grid: RadialGrid
    source_file: Path
    source_hash: str
    source_mode: str
    solver_version: str
    base_pq: dict[str, np.ndarray]
    entity_ids: dict[str, list[str]]


def load_public_feeder(case: str) -> PublicFeeder:
    """Load a known public feeder and its fixed topology; Oberrhein initializes a nominal flow."""
    if case not in CASES:
        raise ValueError(f"Choose a public benchmark case from {list(CASES)}")
    try:
        import pandapower as pp
        from pandapower.networks import create_cigre_network_mv, mv_oberrhein
    except ModuleNotFoundError as exc:
        if exc.name == "pandapower":
            raise ModuleNotFoundError("Install the optional solver with GNN/requirements-ac.txt.") from exc
        raise
    source_file = Path(pp.pp_dir) / "networks" / CASES[case]
    source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
    if case == "cigre_mv":
        net = create_cigre_network_mv(with_der="pv_wind")
        source_mode = "CIGRE MV source factory with pv_wind; source P/Q ratios and fixed transformer ratios"
    else:
        net = mv_oberrhein(scenario="load", cosphi_load=0.98, cosphi_pv=1.0,
                           include_substations=case == "mv_oberrhein")
        source_mode = "Oberrhein load configuration, 0.98 load power factor, unity sgen power factor, fixed taps"
    grid = build_radial_grid(net)
    ids = {"voltage": [f"bus:{key}" for key in grid.bus_ids],
           "thermal": [f"line:{key}" for key in grid.line_ids] + [f"trafo:{key}" for key in grid.trafo_ids]}
    base_pq = {k: net[k][["p_mw", "q_mvar"]].to_numpy(copy=True) for k in ("load", "sgen")}
    return PublicFeeder(case, net, grid, source_file, source_hash, source_mode, pp.__version__, base_pq, ids)


def sample_dispatch(feeder: PublicFeeder, seed: int, index: int) -> dict:
    """Set a reproducible operating point independently of the previous point on this feeder."""
    if not all(isinstance(v, int) and v >= 0 for v in (seed, index)):
        raise ValueError("Seed and scenario index must be nonnegative integers.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    load_scale = rng.uniform(0.2, 1.1)
    sgen_scale = rng.uniform(0.0, 1.0)
    for kind in ("load", "sgen"):
        feeder.net[kind][["p_mw", "q_mvar"]] = feeder.base_pq[kind]
    feeder.net.load["scaling"] = load_scale * rng.uniform(0.85, 1.15, len(feeder.net.load))
    feeder.net.sgen["scaling"] = np.clip(sgen_scale * rng.uniform(0.85, 1.15, len(feeder.net.sgen)), 0, 1)
    return {"id": f"{feeder.name}-{seed}-{index}", "system_load_scaling": load_scale,
            "system_sgen_scaling": sgen_scale}


def apply_dispatch(feeder: PublicFeeder, schedule: pd.DataFrame) -> None:
    """Apply a complete public-case dispatch table in source device orientation and physical units."""
    required = ["entity_id", "p_mw", "q_mvar"]
    if set(schedule.columns) != set(required) or len(schedule.columns) != 3:
        raise ValueError("A dispatch CSV must have exactly the columns entity_id, p_mw, q_mvar.")
    if schedule.entity_id.isna().any() or schedule.entity_id.duplicated().any():
        raise ValueError("Dispatch IDs must be unique source device IDs.")
    identifiers = {kind: [f"{kind}:{key}" for key in feeder.net[kind].index] for kind in ("load", "sgen")}
    if set(schedule.entity_id) != set(identifiers["load"] + identifiers["sgen"]):
        raise ValueError("Dispatch must provide exactly one row for every source load and static generator.")
    indexed = schedule.set_index("entity_id").astype(float)
    if not np.isfinite(indexed.to_numpy()).all() or (indexed.p_mw < 0).any():
        raise ValueError("Dispatch requires finite MW/Mvar and nonnegative device MW for this case.")
    for kind, ids in identifiers.items():
        feeder.net[kind][["p_mw", "q_mvar"]] = indexed.loc[ids, ["p_mw", "q_mvar"]].to_numpy()
        feeder.net[kind]["scaling"] = 1.0


def input_graphs(feeder: PublicFeeder, scenario: str) -> dict[str, Data]:
    """Build identified, label-free bus and branch graphs from the current scheduled dispatch."""
    bus_x, branch_x = operating_features(feeder.net, feeder.grid)
    graphs = {}
    for mode, features, adjacency in (("voltage", bus_x, feeder.grid.voltage_edges),
                                      ("thermal", branch_x, feeder.grid.thermal_edges)):
        graphs[mode] = Data(x=torch.tensor(features, dtype=torch.float32), edge_index=adjacency,
                            feature_names=FEATURE_NAMES[mode], entity_ids=feeder.entity_ids[mode],
                            scenario_id=scenario, physics_estimate=torch.from_numpy(features[:, -1].copy()))
    return graphs
