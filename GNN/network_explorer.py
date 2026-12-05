"""Electrical topology and traceable study-case geography for the public screening workbench."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
import json
from numbers import Integral
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .activs_geography import DEMO_CASE, STATION_FILE, matpower_topology
from .activs_source import SOURCE_SHA256


STATION_SHA256 = "3a92096b6b50ef5d1ee20597fc33b7b0e7a60e963a244f730f1c21d259a89080"
# Verified by reprojecting the original source bus coordinates, documented in NETWORK_GEOGRAPHY.md.
OBERRHEIN_GEOGRAPHIC_SOURCES = {
    "mv_oberrhein": "cde4590d8fa3bd84c1e731f9e499a8b2149a6e9df7a56c193dc88a61c8aca75f",
    "mv_oberrhein_mv": "9233f435b38ba7e4b6860a4994dc81bb534d170ebe035935f2e1fdc1db932c77",
}
SWITCH_COLUMNS = ["switch_id", "bus_id", "branch_id", "closed"]


@dataclass(frozen=True)
class NetworkModel:
    """Original buses, individual two-terminal devices, terminal switches, and drawing provenance."""
    case: str
    source_sha256: str
    coordinate_note: str
    buses: pd.DataFrame
    branches: pd.DataFrame
    switches: pd.DataFrame
    eligible_bus_count: int


def _overview_positions(points: np.ndarray) -> np.ndarray:
    """Normalize the source layout and separate co-located buses only on the electrical drawing."""
    positions = points.astype(float, copy=True)
    span = np.ptp(positions, axis=0).max()
    positions = (positions - positions.mean(axis=0)) / (span or 1.0)
    _, group, counts = np.unique(positions, axis=0, return_inverse=True, return_counts=True)
    for index in np.flatnonzero(counts > 1):
        members = np.flatnonzero(group == index)
        angle = np.arange(len(members)) * 2 * np.pi / len(members)
        positions[members] += 0.002 * np.column_stack((np.cos(angle), np.sin(angle)))
    return positions


def _transmission(path: Path, opened: int | None) -> NetworkModel:
    buses, branches = matpower_topology(path)
    coords_bytes = STATION_FILE.read_bytes()
    if hashlib.sha256(coords_bytes).hexdigest() != STATION_SHA256:
        raise ValueError("The synthetic station coordinate sidecar failed its content check.")
    stations = pd.read_csv(BytesIO(coords_bytes))
    buses = buses.merge(stations, on="bus_id", how="left", validate="one_to_one")
    if buses[["station_id", "lon", "lat"]].isna().any().any():
        raise ValueError("Geographic companion is missing a source bus.")
    buses[["x", "y"]] = _overview_positions(buses[["lon", "lat"]].to_numpy())
    branches["branch_id"] = "branch:" + branches.source_row.astype(str)
    kv = buses.set_index("bus_id").nominal_kv
    branches["solver_element"] = np.where(
        branches.from_bus.map(kv) == branches.to_bus.map(kv), "line", "impedance")
    branches["status"] = np.where(branches.in_service, "In service", "Out of service")
    branches["route_lonlat"] = None
    branches["route_source"] = "Terminal connector"
    if opened is not None:
        eligible = (branches.source_row == opened) & (branches.solver_element == "line") & branches.in_service
        if not isinstance(opened, Integral) or isinstance(opened, bool) or eligible.sum() != 1:
            raise ValueError("The sampled opening must identify an in-service solver line by MATPOWER row.")
        branches.loc[eligible, ["in_service", "status"]] = [False, "Sampled open"]
    return NetworkModel("activsg2000", SOURCE_SHA256,
                        "Texas A&M synthetic substation latitude/longitude. Co-located buses share their station "
                        "point. Geographic lines connect terminal stations directly. Source routes are unavailable.",
                        buses, branches, pd.DataFrame(columns=SWITCH_COLUMNS), len(buses))


def load_network(case: str, *, source_case: Path | None = None, opened_branch_row: int | None = None) -> NetworkModel:
    """Load a complete supported public case; accept the scored scenario's one-based sampled opening."""
    if case == "activsg2000":
        return _transmission(source_case if source_case is not None else DEMO_CASE, opened_branch_row)
    if opened_branch_row is not None or source_case is not None:
        raise ValueError("Only the ACTIVSg2000 study accepts a MATPOWER file or sampled opening.")
    from .feeder_drawing import feeder_network
    from .public_feeder import load_public_feeder

    return feeder_network(load_public_feeder(case))


def neighborhood(model: NetworkModel, bus_id: int, hops: int = 2, max_buses: int = 80) -> NetworkModel:
    """Trace physical neighbors by bus hops, retain open circuits and all parallel source rows between shown buses."""
    if not all(isinstance(k, Integral) and not isinstance(k, bool) for k in (bus_id, hops, max_buses)):
        raise ValueError("Bus ID, hops and bus limit must be integers.")
    if hops < 0 or not 1 <= max_buses <= 250:
        raise ValueError("Use a nonnegative hop radius and a bus limit between 1 and 250.")
    graph = nx.Graph()
    graph.add_nodes_from(model.buses.bus_id)
    graph.add_edges_from(model.branches[["from_bus", "to_bus"]].itertuples(index=False, name=None))
    if bus_id not in graph:
        raise ValueError(f"Unknown source bus ID {bus_id}.")
    reach = nx.single_source_shortest_path_length(graph, bus_id, cutoff=hops)
    # Sorting by distance then source ID preserves a connected capped neighborhood, reproducibly.
    selected = sorted(reach, key=lambda bus: (reach[bus], bus))[:max_buses]
    buses = model.buses.set_index("bus_id").loc[selected].reset_index()
    local = graph.subgraph(selected).copy()
    layout = nx.kamada_kawai_layout(local)
    buses[["x", "y"]] = np.array([layout[bus] for bus in selected])
    branches = model.branches[model.branches.from_bus.isin(selected) & model.branches.to_bus.isin(selected)].copy()
    switches = model.switches[model.switches.branch_id.isin(branches.branch_id)].copy()
    return replace(model, buses=buses, branches=branches, switches=switches, eligible_bus_count=len(reach))
