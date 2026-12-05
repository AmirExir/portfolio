"""Electrical topology and traceable study-case geography for the public screening workbench."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
import json
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pandas as pd

from .activs_geography import DEMO_CASE, STATION_FILE, matpower_topology
from .activs_source import SOURCE_SHA256

if TYPE_CHECKING:
    from .public_feeder import PublicFeeder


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


def feeder_network(feeder: PublicFeeder) -> NetworkModel:
    """Attach drawing provenance to the exact public feeder used by the solver."""
    case = feeder.name
    net = feeder.net
    buses = pd.DataFrame({"bus_id": net.bus.index, "name": net.bus.name.to_numpy(),
                          "nominal_kv": net.bus.vn_kv.to_numpy(), "in_service": net.bus.in_service.to_numpy()})
    points = np.array([json.loads(entry)["coordinates"] for entry in net.bus.geo], dtype=float)
    buses[["x", "y"]] = _overview_positions(points)
    geographic = feeder.source_hash == OBERRHEIN_GEOGRAPHIC_SOURCES.get(case)
    buses["lon"], buses["lat"] = (points.T if geographic else (np.nan, np.nan))
    switches = pd.DataFrame({"switch_id": "switch:" + net.switch.index.astype(str),
                             "bus_id": net.switch.bus.to_numpy(dtype=int),
                             "branch_id": (net.switch.et.map({"l": "line", "t": "trafo"})
                                           + ":" + net.switch.element.astype(str)).to_numpy(),
                             "closed": net.switch.closed.to_numpy()})
    open_circuits = set(switches.loc[~switches.closed, "branch_id"])
    frames = []
    for kind, from_col, to_col in (("line", "from_bus", "to_bus"), ("trafo", "hv_bus", "lv_bus")):
        table = net[kind]
        if kind == "line":
            # Nominal apparent-power equivalent of source ampacity, including derating and parallel units.
            ampacity = table.max_i_ka * table.parallel * table.df
            rating = np.sqrt(3) * table.from_bus.map(net.bus.vn_kv) * ampacity
        else:
            rating = table.sn_mva * table.parallel * table.df
        rows = pd.DataFrame({"branch_id": kind + ":" + table.index.astype(str),
                             "source_row": pd.array([None] * len(table), dtype="Int64"),
                             "from_bus": table[from_col].to_numpy(dtype=int), "to_bus": table[to_col].to_numpy(dtype=int),
                             "kind": "Line" if kind == "line" else "Transformer", "solver_element": kind,
                             "rating_mva": rating.to_numpy(), "parallel_units": table.parallel.to_numpy(dtype=int)})
        rows["rating_ka"] = ampacity.to_numpy() if kind == "line" else np.nan
        switched_open = rows.branch_id.isin(open_circuits)
        available = table.in_service.to_numpy() & rows.from_bus.map(net.bus.in_service) & rows.to_bus.map(net.bus.in_service)
        rows["in_service"] = available & ~switched_open
        rows["status"] = np.select([~available, switched_open], ["Out of service", "Open switch"], default="In service")
        rows["route_lonlat"] = None
        rows["route_source"] = "Terminal connector" if geographic else "Schematic"
        if geographic and kind == "line":
            endpoints = buses.set_index("bus_id")[["lon", "lat"]]
            terminals = np.stack([endpoints.loc[rows.from_bus], endpoints.loc[rows.to_bus]], axis=1)
            for index, raw in enumerate(table.geo):
                if pd.isna(raw):
                    continue
                geometry = json.loads(raw)
                if geometry["type"] != "LineString":
                    raise ValueError("Unexpected public feeder line geometry.")
                path = np.asarray(geometry["coordinates"], dtype=float)
                if np.allclose(path[[0, -1]], terminals[index], rtol=0, atol=1e-5):
                    rows.at[index, "route_lonlat"] = path.tolist()
                    rows.at[index, "route_source"] = "Source line geometry"
                else:
                    rows.at[index, "route_source"] = "Terminal connector (source endpoints differ)"
        frames.append(rows)
    note = ("pandapower generic Oberrhein geography in WGS 84. Co-located buses share their source coordinates. "
            "180 source line shapes match their endpoints. Line 165 and transformers use terminal connectors."
            if geographic else
            "Source drawing coordinates. A geographic reference is unavailable for this case.")
    return NetworkModel(case, feeder.source_hash, note, buses, pd.concat(frames, ignore_index=True),
                        switches, len(buses))


def load_network(case: str, *, source_case: Path | None = None, opened_branch_row: int | None = None) -> NetworkModel:
    """Load a complete supported public case; accept the scored scenario's one-based sampled opening."""
    if case == "activsg2000":
        return _transmission(source_case if source_case is not None else DEMO_CASE, opened_branch_row)
    if opened_branch_row is not None or source_case is not None:
        raise ValueError("Only the ACTIVSg2000 study accepts a MATPOWER file or sampled opening.")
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
