"""Pre-solve balanced radial features for the supported public feeder benchmarks."""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import torch


BUS_FEATURES = ["nominal_kv", "is_slack", "active_degree", "scheduled_load_mw",
                "scheduled_load_mvar", "scheduled_sgen_mw", "scheduled_sgen_mvar",
                "subtree_net_demand_mw", "subtree_net_demand_mvar", "radial_estimate_vm_pu"]
BRANCH_FEATURES = ["is_transformer", "r_pu_per_mva", "x_pu_per_mva", "nominal_capacity_mva",
                   "tap_ratio_along_feeder", "subtree_net_demand_mw", "subtree_net_demand_mvar",
                   "upstream_estimate_vm_pu", "downstream_estimate_vm_pu", "radial_estimate_loading_pct"]


@dataclass
class RadialGrid:
    """Source tree order and equipment indices aligned to the two graph representations."""

    bus_ids: pd.Index
    line_ids: pd.Index
    trafo_ids: pd.Index
    roots: np.ndarray
    setpoints: np.ndarray
    # In source equipment order, start/end use zero-based offsets into bus_ids.
    start: np.ndarray
    end: np.ndarray
    parent: np.ndarray
    child: np.ndarray
    walk: list[int]
    r: np.ndarray
    x: np.ndarray
    capacity: np.ndarray
    tap: np.ndarray
    bus_static: np.ndarray
    branch_static: np.ndarray
    voltage_edges: torch.Tensor
    thermal_edges: torch.Tensor


def _active_ids(net, kind: str, switch_type: str) -> pd.Index:
    opened = net.switch.loc[(net.switch.et == switch_type) & ~net.switch.closed, "element"]
    equipment = net[kind]
    return equipment.index[equipment.in_service & ~equipment.index.isin(opened)]


def build_radial_grid(net) -> RadialGrid:
    """Establish source-fed radial trees; reject unsupported topologies or equipment."""
    if not net.bus.in_service.all() or not set(net.switch.et) <= {"l", "t"}:
        raise ValueError("Feeder features require energized source buses and line/transformer switches.")
    line_ids = _active_ids(net, "line", "l")
    trafo_ids = _active_ids(net, "trafo", "t")
    line, trafo = net.line.loc[line_ids], net.trafo.loc[trafo_ids]
    buses = net.bus.index
    start = buses.get_indexer(np.r_[line.from_bus, trafo.hv_bus])
    end = buses.get_indexer(np.r_[line.to_bus, trafo.lv_bus])
    if min(start.min(), end.min()) < 0:
        raise ValueError("Active benchmark branch is missing a terminal bus.")
    eg = net.ext_grid.loc[net.ext_grid.in_service]
    roots = buses.get_indexer(eg.bus)
    tree = nx.Graph()
    tree.add_nodes_from(range(len(buses)))
    for branch, (a, b) in enumerate(zip(start, end)):
        tree.add_edge(a, b, branch=branch)
    if (tree.number_of_edges() != len(start) or not nx.is_forest(tree)
            or (roots < 0).any() or len(set(roots)) != len(roots)
            or any(len(c.intersection(roots)) != 1 for c in nx.connected_components(tree))):
        raise ValueError("Radial pre-solve features require one slack per tree and no loops or parallel paths.")
    parent = np.empty_like(start)
    child = np.empty_like(start)
    order = []
    for root in roots:
        for p, c in nx.bfs_edges(tree, root):
            i = tree[p][c]["branch"]
            order.append(i)
            parent[i], child[i] = p, c

    # Unit-base impedance (pu per MVA at nominal voltage), including parallel units.
    kv = net.bus.vn_kv.to_numpy(dtype=float)
    line_kv = kv[start[:len(line)]]
    if not np.array_equal(line_kv, kv[end[:len(line)]]) or not np.allclose(
        np.r_[trafo.vn_hv_kv, trafo.vn_lv_kv], np.r_[kv[start[len(line):]], kv[end[len(line):]]]
    ):
        raise ValueError("Rated terminal voltage must match the source bus voltage for this approximation.")
    lr = line.length_km.to_numpy() / (line_kv**2 * line.parallel.to_numpy())
    tr_scale = 1.0 / (100.0 * trafo.sn_mva * trafo.parallel)
    r = np.r_[line.r_ohm_per_km * lr, trafo.vkr_percent * tr_scale]
    x = np.r_[line.x_ohm_per_km * lr, np.sqrt(trafo.vk_percent**2 - trafo.vkr_percent**2) * tr_scale]
    capacity = np.r_[np.sqrt(3.0) * line_kv * line.max_i_ka * line.df * line.parallel,
                     trafo.sn_mva * trafo.parallel * trafo.df]
    configured = trafo.tap_pos.notna()
    taps = trafo.loc[configured]
    if (not taps.tap_side.eq("hv").all() or not taps.tap_changer_type.eq("Ratio").all()
            or not taps.tap_step_degree.dropna().eq(0).all()):
        raise ValueError("Benchmark approximation supports the source's HV-side magnitude taps.")
    # pandapower applies no ratio increment when no numeric position is configured.
    step = (trafo.tap_pos - trafo.tap_neutral) * trafo.tap_step_percent / 100
    increment = np.where(configured, step, 0.0)
    tap = np.r_[np.ones(len(line)), 1.0 / (1.0 + increment)]
    tap = np.where(start == parent, tap, 1.0 / tap)
    if not np.isfinite(np.column_stack((r, x, capacity, tap))).all() or np.any(capacity <= 0) or np.any(tap <= 0):
        raise ValueError("Invalid benchmark impedance, rating or tap data.")

    voltage_edges = torch.as_tensor(np.array([np.r_[start, end], np.r_[end, start]]), dtype=torch.long)
    adjacency = []
    for n in tree:
        incident = [tree[n][neighbor]["branch"] for neighbor in tree[n]]
        adjacency.extend((i, j) for i in incident for j in incident if i != j)
    thermal_edges = torch.tensor(adjacency, dtype=torch.long).reshape(-1, 2).T.contiguous()
    bus_static = np.column_stack((kv, np.isin(np.arange(len(buses)), roots), [tree.degree(n) for n in tree]))
    branch_static = np.column_stack((np.arange(len(start)) >= len(line), r, x, capacity, tap))
    return RadialGrid(buses, line_ids, trafo_ids, roots, eg.vm_pu.to_numpy(), start, end,
                      parent, child, order, r, x, capacity, tap, bus_static, branch_static,
                      voltage_edges, thermal_edges)


def _scheduled_by_bus(equipment: pd.DataFrame, buses: pd.Index) -> np.ndarray:
    active = equipment.loc[equipment.in_service]
    offsets = buses.get_indexer(active.bus)
    schedule = active[["p_mw", "q_mvar"]].to_numpy() * active.scaling.to_numpy()[:, None]
    if (offsets < 0).any() or not np.isfinite(schedule).all():
        raise ValueError("Missing terminal bus or nonfinite power schedule.")
    aggregated = np.zeros((len(buses), 2))
    np.add.at(aggregated, offsets, schedule)
    return aggregated


def operating_features(net, grid: RadialGrid) -> tuple[np.ndarray, np.ndarray]:
    """Estimate branch transfers and voltage magnitudes using only pre-solve schedules."""
    loads = _scheduled_by_bus(net.load, grid.bus_ids)
    generation = _scheduled_by_bus(net.sgen, grid.bus_ids)
    demand = loads - generation
    for i in reversed(grid.walk):
        demand[grid.parent[i]] += demand[grid.child[i]]
    p, q = demand[grid.child].T
    vm = np.empty(len(grid.bus_ids))
    vm[grid.roots] = grid.setpoints
    drop = grid.r * p + grid.x * q
    for i in grid.walk:
        vm[grid.child[i]] = grid.tap[i] * vm[grid.parent[i]] - drop[i]
    loading = 100 * np.hypot(p, q) / grid.capacity
    buses = np.column_stack((grid.bus_static, loads, generation, demand, vm))
    branches = np.column_stack((grid.branch_static, p, q, vm[grid.parent], vm[grid.child], loading))
    if not np.isfinite(buses).all() or not np.isfinite(branches).all():
        raise ValueError("A pre-solve feature is nonfinite.")
    return buses, branches
