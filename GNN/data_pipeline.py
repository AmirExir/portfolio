"""Validated scenario graphs from CSV; input feature values remain in source units.

The bundled CSVs contain preprocessed values with no inverse transform. Their
supplied class labels are preserved; voltage/loading are never predictor inputs.
"""
from pathlib import Path
import hashlib
import json
from io import BytesIO
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
if __package__:
    from .provenance import RAW_BUS_FEATURES, RAW_NOTE, validate_study_manifest
else:
    from provenance import RAW_BUS_FEATURES, RAW_NOTE, validate_study_manifest

Mode = Literal["voltage", "thermal"]
FEATURES = {
    "voltage": ("load_MW", "p_inj_mw", "active_branch_count"),
    "thermal": ("x_pu", "length_km"),
}
CLASS_COUNTS = {"voltage": 5, "thermal": 4}
# These exact published demo bytes have two ordered, oppositely directed
# blocks per scenario. Other CSV schemas can contain real opposing circuits.
DEMO_EDGE_SHA256 = "dbb2080fdf4af4c18a2a4559b3509f57e2b942e6fe57213dec60214a3f663324"
DEMO_BUS_SHA256 = "5717820a5e9caddaa0941020b00af749d4067a3692b3011a5ff1d9901d4ace8f"
SOURCE_NOTE = (
    "The bundled CSV features are already preprocessed and their original scaler "
    "and label thresholds are unavailable. Scores are exploratory: they do not "
    "establish physical accuracy or independence of upstream preprocessing. "
    "Voltage/loading measurements and their derived features are excluded from predictors."
)


def _require(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")
    if frame.loc[:, list(columns)].isna().any().any():
        raise ValueError(f"{name} contains missing values in required columns")


def _numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    values = frame.loc[:, list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values in {', '.join(columns)}")
    return values


def _labels(frame: pd.DataFrame, column: str, classes: int) -> torch.Tensor:
    values = _numeric(frame, (column,)).ravel()
    if not np.equal(values, np.floor(values)).all() or ((values < 0) | (values >= classes)).any():
        raise ValueError(f"{column} must contain integer class IDs from 0 to {classes - 1}")
    return torch.tensor(values, dtype=torch.long)


def _active_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """Honor explicit equipment status; do not invent status when absent."""
    _require(edges, ("from_bus", "to_bus", "in_service"), "edge data")
    status = edges["in_service"].map(lambda v: str(v).strip().lower())
    if not status.isin(("true", "false", "1", "0")).all():
        raise ValueError("in_service must contain booleans or 0/1 values")
    return edges.loc[status.isin(("true", "1"))]


def _edge_tensor(pairs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).t().contiguous()


def voltage_graph(buses: pd.DataFrame, edges: pd.DataFrame, scenario_id: str, *, labeled: bool = True) -> Data:
    """Build a bus graph with supplied labels and both directions of active branches."""
    inputs = ("bus", "load_MW", "p_inj_mw")
    _require(buses, (*inputs, "voltage_class") if labeled else inputs, "bus data")
    if buses.empty or buses["bus"].duplicated().any():
        raise ValueError("Each scenario must contain unique bus IDs and at least one bus")
    active = _active_edges(edges)
    mapping = {bus: index for index, bus in enumerate(buses["bus"])}
    # Validate even open branch endpoints so malformed source topology cannot disappear.
    if not set(edges["from_bus"]).union(edges["to_bus"]).issubset(mapping):
        raise ValueError("Branch endpoint references a bus missing from its scenario")
    pairs = []
    counts = np.zeros(len(buses))
    for start, end in active[["from_bus", "to_bus"]].itertuples(index=False, name=None):
        i, j = mapping[start], mapping[end]
        pairs.extend(((i, j), (j, i)))
        counts[i] += 1
        counts[j] += 1
    features = np.column_stack((_numeric(buses, ("load_MW", "p_inj_mw")), counts))
    return Data(
        x=torch.tensor(features, dtype=torch.float32),
        y=_labels(buses, "voltage_class", CLASS_COUNTS["voltage"]) if labeled else None,
        edge_index=_edge_tensor(pairs), scenario_id=str(scenario_id),
        feature_names=list(FEATURES["voltage"]), class_count=CLASS_COUNTS["voltage"],
        entity_ids=[str(bus) for bus in buses["bus"]],
        excluded_open_branches=len(edges) - len(active),
    )


def thermal_graph(edges: pd.DataFrame, scenario_id: str, *, labeled: bool = True) -> Data:
    """Build an active-line graph; shared endpoints connect line nodes both ways."""
    inputs = ("x_pu", "length_km")
    _require(edges, (*inputs, "thermal_class") if labeled else inputs, "edge data")
    active = _active_edges(edges)
    if active.empty:
        raise ValueError(f"Scenario {scenario_id} has no active lines to classify")
    bus_to_lines: dict[object, set[int]] = {}
    entities = []
    for index, (row_id, start, end) in enumerate(active[["from_bus", "to_bus"]].itertuples(name=None)):
        for bus in (start, end):
            bus_to_lines.setdefault(bus, set()).add(index)
        entities.append(f"{start} → {end} (source row {row_id})")
    pairs = set()
    for lines in bus_to_lines.values():
        pairs.update((left, right) for left in lines for right in lines if left != right)
    return Data(
        x=torch.tensor(_numeric(active, FEATURES["thermal"]), dtype=torch.float32),
        y=_labels(active, "thermal_class", CLASS_COUNTS["thermal"]) if labeled else None,
        edge_index=_edge_tensor(sorted(pairs)), scenario_id=str(scenario_id),
        feature_names=list(FEATURES["thermal"]), class_count=CLASS_COUNTS["thermal"],
        entity_ids=entities, excluded_open_branches=len(edges) - len(active),
    )


def build_graphs(buses: pd.DataFrame, edges: pd.DataFrame, mode: Mode, *, labeled: bool = True) -> list[Data]:
    """Build one graph per scenario without fitting any preprocessing statistics."""
    if mode not in FEATURES:
        raise ValueError(f"Unknown classification mode: {mode}")
    _require(edges, ("scenario",), "edge data")
    if edges.empty:
        raise ValueError("Edge data must contain at least one scenario")
    if mode == "voltage":
        _require(buses, ("scenario",), "bus data")
        if set(buses.scenario) != set(edges.scenario):
            raise ValueError("Bus and edge scenario IDs must match")
    bus_groups = dict(tuple(buses.groupby("scenario", sort=False))) if mode == "voltage" else {}
    graphs = []
    for scenario, scenario_edges in edges.groupby("scenario", sort=True):
        if mode == "voltage":
            graph = voltage_graph(bus_groups[scenario], scenario_edges, str(scenario), labeled=labeled)
        else:
            graph = thermal_graph(scenario_edges, str(scenario), labeled=labeled)
        graphs.append(graph)
    return graphs


def _first_demo_block(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one observation per verified mirror pair, retaining same-direction parallel rows."""
    count = len(frame) // 2
    first = frame.iloc[:count].reset_index(drop=True)
    reverse = frame.iloc[count:].rename(columns={"from_bus": "to_bus", "to_bus": "from_bus"})
    if not first.equals(reverse[first.columns].reset_index(drop=True)):
        raise ValueError("Expected matching forward and reverse blocks in the bundled edge table")
    return frame.iloc[:count]


def load_csv_graphs(mode: Mode, directory: Path | str | None = None, *, require_traceable: bool = False,
                    prediction_inputs: bool = False, legacy_demo: bool = False) -> list[Data]:
    """Load inspectable CSV sources, never deserialize a pickled graph artifact."""
    source = Path(directory) if directory is not None else Path(__file__).resolve().parent
    manifest_path = source / ("prediction_manifest.json" if prediction_inputs else "study_manifest.json")
    traceable = manifest_path.is_file()
    if (require_traceable or prediction_inputs) and not traceable:
        raise ValueError(f"Traceable study data requires {manifest_path.name}; bundled demo provenance cannot be inferred.")
    edge_bytes = (source / "edge_scenarios.csv").read_bytes()
    bundled_edges = not traceable and hashlib.sha256(edge_bytes).hexdigest() == DEMO_EDGE_SHA256
    paired_demo = bundled_edges and not legacy_demo
    contents = {"edge_scenarios.csv": edge_bytes}
    if mode == "voltage" or traceable or paired_demo:
        contents["bus_scenarios.csv"] = (source / "bus_scenarios.csv").read_bytes()
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()}
    # Keep external case and equipment identifiers such as "001" distinct from "1".
    id_types = dict.fromkeys(("scenario", "bus", "from_bus", "to_bus", "branch_id"), str) if traceable else None
    edges = pd.read_csv(BytesIO(contents["edge_scenarios.csv"]), dtype=id_types)
    buses = pd.read_csv(BytesIO(contents["bus_scenarios.csv"]), dtype=id_types) if "bus_scenarios.csv" in contents else pd.DataFrame()
    if paired_demo:
        if hashes.get("bus_scenarios.csv") != DEMO_BUS_SHA256:
            raise ValueError("The paired demo edge table requires its matching bundled bus source")
        edges = pd.concat([_first_demo_block(group) for _, group in edges.groupby("scenario", sort=False)])
    manifest = validate_study_manifest(manifest_path, buses, edges, hashes, mode, labeled=not prediction_inputs) if traceable else None
    graphs = build_graphs(buses, edges, mode, labeled=not prediction_inputs)
    bus_groups = {str(s): frame for s, frame in buses.groupby("scenario")} if not buses.empty else {}
    edge_groups = {str(s): frame for s, frame in edges.groupby("scenario")}
    graph_contract = "source_csv_v1"
    if traceable:
        graph_contract = "raw_physical_v1"
    elif bundled_edges:
        graph_contract = "paired_demo_v2" if paired_demo else "legacy_demo_v1"
    for graph in graphs:
        graph.graph_contract_id = graph_contract
        graph.source_hashes = hashes
        definition = None
        if paired_demo:
            graph.source_note = SOURCE_NOTE + " Matching reverse records are counted once. Endpoint load and injection are source values with unverified timing."
        if manifest:
            graph.study_manifest = manifest
            definition = manifest["scenarios"][graph.scenario_id]
            if not prediction_inputs:
                graph.source_note = RAW_NOTE
                graph.split_group_id = definition["split_group_id"]
        if mode == "voltage" and traceable:
            names = ("load_Mvar", "q_inj_mvar")
            extra = _numeric(bus_groups[graph.scenario_id], names)
            graph.x = torch.cat((graph.x, torch.tensor(extra, dtype=torch.float32)), dim=1)
            graph.feature_names = [*graph.feature_names, *names]
        if mode == "thermal":
            active = _active_edges(edge_groups[graph.scenario_id])
            if traceable or paired_demo:
                node_features = RAW_BUS_FEATURES if traceable else ("load_MW", "p_inj_mw")
                by_bus = bus_groups[graph.scenario_id].set_index("bus")
                columns = [by_bus.loc[active[f"{end}_bus"], list(node_features)].to_numpy(dtype=float)
                           for end in ("from", "to")]
                names = [f"{end}_{name}" for end in ("from", "to") for name in node_features]
                if definition:
                    columns.append(active[[f"{definition['rating_basis']}_rating_mva"]].to_numpy(dtype=float))
                    names.append("selected_rating_mva")
                    graph.entity_ids = active.branch_id.astype(str).tolist()
                extra = torch.tensor(np.column_stack(columns), dtype=torch.float32)
                graph.x = torch.cat((graph.x, extra), dim=1)
                graph.feature_names = [*graph.feature_names, *names]
        if bundled_edges or traceable:
            graph.baseline_entity_scope = definition["source_case_sha256"] if definition else DEMO_EDGE_SHA256
            graph.baseline_entity_keys = graph.entity_ids
            graph.baseline_entity_kind = "bus" if mode == "voltage" else "branch ID"
            if mode == "thermal" and bundled_edges:
                graph.baseline_entity_kind = "unordered endpoint corridor (parallel records pooled)"
                graph.baseline_entity_keys = [json.dumps(sorted((str(a), str(b))))
                                              for a, b in active[["from_bus", "to_bus"]].itertuples(index=False, name=None)]
    return graphs
