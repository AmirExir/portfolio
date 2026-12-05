"""Seeded, balanced AC training data for public Oberrhein and CIGRE feeders."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch_geometric.data import Data

from .public_feeder import CASES, FEATURE_NAMES, PublicFeeder, input_graphs, load_public_feeder, sample_dispatch
from .radial_features import RadialGrid

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet


SOLVER_SETTINGS = dict(algorithm="nr", init="dc", trafo_model="t", trafo_loading="current",
                       check_connectivity=True, calculate_voltage_angles=True,
                       tolerance_mva=1e-8, max_iteration=30, numba=False, run_control=False)
LIMITS = {"voltage": [0.95, 1.05], "thermal": [100.0]}


@dataclass
class ACStudy:
    """Paired bus and branch graphs for the same AC operating scenarios."""

    graphs: dict[str, list[Data]]
    metadata: dict[str, Any]


def violation_mask(mode: str, values: np.ndarray) -> np.ndarray:
    """Apply the experiment's strict outside-band or above-rating criterion."""
    if not np.isfinite(values).all():
        raise ValueError("Violation criteria require finite physical values.")
    if mode == "voltage":
        lower, upper = LIMITS[mode]
        return (values < lower) | (values > upper)
    if mode == "thermal":
        return values > LIMITS[mode][0]
    raise ValueError(f"Unknown study mode {mode!r}")


def solved_targets(net: pandapowerNet, grid: RadialGrid) -> tuple[np.ndarray, np.ndarray]:
    """Verify bus voltages and both-terminal currents against solver-reported utilization."""
    if not net.converged:
        raise ValueError("AC power flow did not converge.")
    vm = net.res_bus.loc[grid.bus_ids, "vm_pu"].to_numpy(copy=True)
    line, trafo = net.line.loc[grid.line_ids], net.trafo.loc[grid.trafo_ids]
    res_l, res_t = net.res_line.loc[grid.line_ids], net.res_trafo.loc[grid.trafo_ids]
    i_line = np.maximum(res_l.i_from_ka, res_l.i_to_ka)
    line_pct = 100.0 * i_line / (line.max_i_ka * line.df * line.parallel)
    tr_util = np.maximum(res_t.i_hv_ka * trafo.vn_hv_kv, res_t.i_lv_ka * trafo.vn_lv_kv)
    trafo_pct = 100.0 * np.sqrt(3.0) * tr_util / (trafo.sn_mva * trafo.parallel * trafo.df)
    loading = np.r_[line_pct, trafo_pct]
    if (not np.isfinite(vm).all() or not np.isfinite(loading).all() or (vm <= 0).any()
            or (loading < 0).any() or not np.allclose(loading, np.r_[res_l.loading_percent, res_t.loading_percent],
                                                       atol=1e-8, rtol=1e-9)):
        raise ValueError("Unserved bus, invalid solved value or disagreement with terminal-current ratings.")
    return vm, loading


def solve_operating_point(feeder: PublicFeeder, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """Solve the current operating condition and independently check the terminal currents."""
    import pandapower as pp

    try:
        pp.runpp(feeder.net, **SOLVER_SETTINGS)
        return solved_targets(feeder.net, feeder.grid)
    except (pp.LoadflowNotConverged, ValueError, FloatingPointError) as exc:
        raise RuntimeError(f"{scenario}: rejected AC scenario: {exc}") from exc


def generate_study(case: str = "mv_oberrhein", scenarios: int = 60, seed: int = 42) -> ACStudy:
    """Solve independent operating samples of a fixed public case; abort on any failed solve.

    Both modes include binary labels, continuous AC targets and independent pre-solve
    estimates. Keep the returned study in memory to compare models on identical graphs.
    """
    if case not in CASES or not isinstance(scenarios, int) or scenarios < 1 or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Use a case in {list(CASES)}, at least one scenario and a nonnegative integer seed.")
    feeder = load_public_feeder(case)
    net, grid = feeder.net, feeder.grid
    generator_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (Path(__file__), Path(__file__).with_name("radial_features.py"),
                                     Path(__file__).with_name("public_feeder.py"))}
    metadata = {
        "dataset": "Public feeder balanced AC steady-state benchmark v1", "case": case,
        "source_case": feeder.source_file.name, "source_case_sha256": feeder.source_hash,
        "generator_sha256": generator_hashes, "pandapower": feeder.solver_version, "numpy": np.__version__,
        "executed_at": datetime.now(timezone.utc).isoformat(), "solver_settings": SOLVER_SETTINGS.copy(),
        "source_mode": feeder.source_mode,
        "sampling": "PCG64 SeedSequence([seed,index]); uniform system load [0.2,1.1], sgen [0,1]; independent local uniform multipliers [0.85,1.15], then clip sgen scaling to [0,1]",
        "seed": seed, "requested_scenarios": scenarios,
        "source_inventory": {name: len(net[name]) for name in ("bus", "line", "trafo", "switch", "load", "sgen", "ext_grid")},
        "through_connected_inventory": {"line": len(grid.line_ids), "trafo": len(grid.trafo_ids)},
        "open_switches": int((~net.switch.closed).sum()),
        "bus_nominal_kv": sorted(map(float, net.bus.vn_kv.unique())),
        "condition": "intact fixed source topology with source switch status and intact normal ratings",
        "features": FEATURE_NAMES, "groups": "Independent complete scenario at fixed topology; no temporal or unseen-grid holdout",
        "criteria": {"voltage": "vm_pu < 0.95 or vm_pu > 1.05", "thermal": "max terminal current > source continuous rated current after derating and parallel scaling"},
        "target_units": {"voltage": "pu", "thermal": "percent"}, "scenario_inputs": [],
    }
    graphs: dict[str, list[Data]] = {"voltage": [], "thermal": []}
    for index in range(scenarios):
        definition = sample_dispatch(feeder, seed, index)
        scenario = definition["id"]
        samples = input_graphs(feeder, scenario)
        vm, loading = solve_operating_point(feeder, scenario)
        metadata["scenario_inputs"].append({**definition, "solver_converged": True})
        for mode, target in (("voltage", vm), ("thermal", loading)):
            graph = samples[mode]
            graph.y = torch.from_numpy(violation_mask(mode, target)).long()
            graph.physical_target = torch.from_numpy(target)
            graph.physics_baseline_prediction = torch.from_numpy(violation_mask(mode, graph.physics_estimate.numpy())).long()
            graph.class_count = 2
            graph.baseline_entity_keys = graph.entity_ids
            graph.baseline_entity_scope = feeder.source_hash
            graph.baseline_entity_kind = "typed source equipment ID within the same case hash"
            graph.split_group_id = scenario
            graph.source_hashes = {feeder.source_file.name: feeder.source_hash, **generator_hashes}
            graph.study_manifest = metadata
            graph.source_note = "Independent operating points of a public generic balanced AC feeder benchmark."
            graphs[mode].append(graph)
    return ACStudy(graphs=graphs, metadata=metadata)
