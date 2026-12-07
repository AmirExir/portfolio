"""Source-numbered editable cases for AEGLab's balanced, positive-sequence studies."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .activs_geography import DEMO_CASE
from .activs_source import SOURCE_SHA256, load_activs
from .aeg_matpower import MAX_UPLOAD_BYTES, read_matpower
from .feeder_drawing import feeder_network
from .network_explorer import load_network


DEMO_CASES = {
    "ieee14": "IEEE 14-bus", "ieee24": "IEEE RTS 24-bus", "ieee118": "IEEE 118-bus",
    "pegase9241": "PEGASE 9,241-bus European transmission equivalent",
    "activsg2000": "ACTIVSg2000 synthetic Texas", "cigre_mv": "CIGRE medium-voltage feeder",
    "mv_oberrhein": "Oberrhein 320-bus distribution network",
    "raw3": "Three-bus teaching case · PSS®E RAW",
    "texas2000_epc": "Texas 2000 PSLF EPC · June 2016",
    "activsg2000_aux": "ACTIVSg2000 PowerWorld AUX · February 2018",
}
UPLOAD_EXTENSIONS = ("m", "raw", "epc", "aux", "gz")
_TERMINALS = {"line": ("from_bus", "to_bus"), "trafo": ("hv_bus", "lv_bus"), "impedance": ("from_bus", "to_bus")}
_LABELS = {"line": "Line", "trafo": "Transformer", "impedance": "Impedance", "switch": "Switch",
           "ext_grid": "Reference source", "gen": "Generator", "sgen": "Static generator",
           "load": "Load", "shunt": "Shunt"}


@dataclass(frozen=True)
class AegCase:
    """Source case and its element lookups. Solvers must edit independent copies of net."""
    case_id: str
    name: str
    source_sha256: str
    net: Any
    buses: pd.DataFrame
    branches: pd.DataFrame
    equipment: pd.DataFrame
    notes: tuple[str, ...]
    source_data: bytes | None = field(default=None, repr=False, compare=False)
    source_filename: str | None = None


def _buses(net: Any, source_ids: np.ndarray) -> pd.DataFrame:
    if len(set(source_ids)) != len(net.bus):
        raise ValueError("Ambiguous source bus identities.")
    names = net.bus.name.to_numpy()
    return pd.DataFrame({"bus_id": source_ids, "pp_index": net.bus.index.to_numpy(),
                         "name": np.where(pd.notna(names), names, source_ids).astype(str),
                         "nominal_kv": net.bus.vn_kv.to_numpy(), "in_service": net.bus.in_service.to_numpy(),
                         "lon": np.nan, "lat": np.nan})


def _native_branches(net: Any, by_pp: pd.Series, rated: bool) -> pd.DataFrame:
    frames = []
    for kind, (start, end) in _TERMINALS.items():
        table = net[kind]
        if table.empty:
            continue
        rating = np.nan
        if rated:
            base = np.sqrt(3) * table[start].map(net.bus.vn_kv) * table.max_i_ka if kind == "line" else table.sn_mva
            rating = (base * table.parallel * table.df).to_numpy()
        frames.append(pd.DataFrame({"branch_id": kind + ":" + table.index.astype(str), "kind": _LABELS[kind],
                                    "from_bus": table[start].map(by_pp).to_numpy(), "to_bus": table[end].map(by_pp).to_numpy(),
                                    "pp_table": kind, "pp_index": table.index.to_numpy(), "source_row": pd.NA,
                                    "in_service": table.in_service.to_numpy(), "rating_mva": rating}))
    return pd.concat(frames, ignore_index=True)


def _place_buses(buses: pd.DataFrame, branches: pd.DataFrame) -> None:
    """Draw each island by hop level in O(buses + branches); the layout has no geographic meaning."""
    graph = nx.Graph()
    graph.add_nodes_from(buses.bus_id)
    graph.add_edges_from(branches[["from_bus", "to_bus"]].itertuples(index=False, name=None))
    points = {}
    offset = 0
    for component in nx.connected_components(graph):
        distance = nx.single_source_shortest_path_length(graph, min(component))
        levels: dict[int, list[int]] = {}
        for bus, level in distance.items():
            levels.setdefault(level, []).append(bus)
        height = max(map(len, levels.values()))
        for level, nodes in levels.items():
            for row, bus in enumerate(sorted(nodes)):
                points[bus] = (float(level), offset + row - (len(nodes) - 1) / 2)
        offset += height + 2
    positions = np.array([points[b] for b in buses.bus_id])
    span = np.ptp(positions, axis=0)
    normalized = (positions - positions.mean(axis=0)) / np.where(span > 0, span, 1)
    buses[["x", "y"]] = normalized * [1.5, 1.0]


def _complete(case_id: str, name: str, digest: str, net: Any, buses: pd.DataFrame, branches: pd.DataFrame,
              notes: tuple[str, ...]) -> AegCase:
    buses, branches = buses.copy(), branches.copy()
    if "pp_index" not in buses:
        buses["pp_index"] = buses.bus_id
    ids = buses.set_index("pp_index").bus_id
    if (not ids.index.is_unique or not ids.is_unique or set(ids.index) != set(net.bus.index)
            or not branches.branch_id.is_unique or branches.duplicated(["pp_table", "pp_index"]).any()):
        raise ValueError("Ambiguous bus or branch mapping to solver inputs.")
    buses["equipment_id"] = "bus:" + buses.bus_id.astype(str)
    if "x" not in buses:
        _place_buses(buses, branches)
    if "route_lonlat" not in branches:
        branches["route_lonlat"] = None
        branches["route_source"] = "Schematic"
    if "emergency_rating_mva" not in branches:
        branches["emergency_rating_mva"] = np.nan
    if "status" not in branches:
        branches["status"] = np.where(branches.in_service, "In service", "Out of service")
    branches["solver_element"] = branches.pp_table
    branch_key = branches.set_index(["pp_table", "pp_index"]).branch_id.to_dict()
    # Physical branch availability (including open switches) is different from its
    # own service flag. An edit to that flag must never implicitly close a switch.
    available = []
    for kind, (start, end) in _TERMINALS.items():
        rows = branches.loc[branches.pp_table.eq(kind)]
        if set(net[kind].index) != set(rows.pp_index):
            raise ValueError(f"Incomplete {kind} source branch map.")
        side = net[kind].loc[rows.pp_index, [start, end]].apply(lambda s: s.map(ids)).to_numpy(dtype=int)
        source = rows[["from_bus", "to_bus"]].to_numpy(dtype=int)
        if not np.array_equal(np.sort(side, axis=1), np.sort(source, axis=1)):
            raise ValueError(f"Converted {kind} terminals disagree with original circuit.")
        available.extend(zip(rows.branch_id, net[kind].loc[rows.pp_index, "in_service"], strict=True))
    bus_rows = buses[["equipment_id", "name", "pp_index", "bus_id", "in_service", "nominal_kv"]].assign(
        kind="Bus", pp_table="bus")
    br_rows = branches.copy()
    br_rows["equipment_id"] = br_rows.branch_id
    br_rows["in_service"] = br_rows.branch_id.map(dict(available))
    fallback = br_rows["kind"] + " " + br_rows.from_bus.astype(str) + " – " + br_rows.to_bus.astype(str)
    names = br_rows.get("name", pd.Series(pd.NA, index=br_rows.index, dtype="string")).astype("string")
    for kind, subset in br_rows.groupby("pp_table"):
        source = subset.pp_index.map(net[kind]["name"]).astype("string")
        names.loc[subset.index] = names.loc[subset.index].replace("", pd.NA).fillna(source)
    br_rows["name"] = names.replace("", pd.NA).fillna(fallback)
    collected = [bus_rows, br_rows.drop(columns=["route_lonlat", "route_source"])]
    for table_name in ("ext_grid", "gen", "sgen", "load", "shunt", "switch"):
        device = net[table_name]
        if device.empty:
            continue
        frame = pd.DataFrame({"equipment_id": table_name + ":" + device.index.astype(str), "pp_index": device.index,
                              "kind": _LABELS[table_name], "pp_table": table_name, "bus_id": device.bus.map(ids).to_numpy(),
                              "name": device.name.fillna("").astype(str).to_numpy(),
                              "in_service": device["closed" if table_name == "switch" else "in_service"].to_numpy()})
        if "source_key" in device:
            known = device.source_key.notna().to_numpy()
            frame.loc[known, "equipment_id"] = device.source_key[known].to_numpy()
        if "source_device_id" in device:
            frame["source_device_id"] = device.source_device_id.to_numpy()
        if "source_kind" in device:
            frame["kind"] = device.source_kind.fillna(_LABELS[table_name]).to_numpy()
        for col in ("p_mw", "q_mvar", "vm_pu", "min_p_mw", "max_p_mw", "min_q_mvar", "max_q_mvar", "scaling"):
            if col in device:
                frame[col] = device[col].to_numpy()
        if table_name == "switch":
            controlled, peers = [], []
            for sw in device.itertuples():
                if sw.et == "b":
                    controlled.append(None)
                    peers.append(int(ids.at[sw.element]))
                else:
                    controlled.append(branch_key[({"l": "line", "t": "trafo"}[sw.et], sw.element)])
                    peers.append(None)
            frame["branch_id"], frame["from_bus"], frame["to_bus"] = controlled, frame.bus_id, peers
        collected.append(frame)
    equip = pd.concat([frame.dropna(axis="columns", how="all") for frame in collected], ignore_index=True)
    for col in ("bus_id", "from_bus", "to_bus", "source_row"):
        if col in equip:
            equip[col] = pd.array(equip[col], dtype="Int64")
    if not equip.equipment_id.is_unique:
        raise ValueError("Source equipment IDs are ambiguous.")
    return AegCase(case_id, name, digest, net, buses, branches, equip, notes)


def _mark_generators(net: Any, source_keys: list[str] | None = None) -> None:
    mapping = net._from_ppc_lookups["gen"]
    for kind, group in mapping.groupby("element_type"):
        if kind not in {"gen", "sgen", "ext_grid"}:
            raise ValueError("The importer could not retain a source generator.")
        labels = [source_keys[i] if source_keys else f"generator:{i + 1}" for i in group.index]
        net[kind].loc[group.element.astype(int), "source_key"] = labels


def load_demo(case_id: str) -> AegCase:
    """Create an independent copy of a public transmission or distribution input with original identities."""
    if case_id not in DEMO_CASES:
        raise ValueError("Unknown public AEGLab case.")
    name = DEMO_CASES[case_id]
    if case_id == "raw3":
        path = Path(__file__).parent / "demo" / "psse" / "three_bus.raw"
        return replace(load_upload(path.name, path.read_bytes()), case_id=case_id, name=name)
    if case_id in ("texas2000_epc", "activsg2000_aux"):
        from .powerworld_case import AUX_SHA256, DEMO_AUX
        from .pslf_case import DEMO_EPC, DEMO_SHA256

        path, expected = (DEMO_EPC, DEMO_SHA256) if case_id == "texas2000_epc" else (DEMO_AUX, AUX_SHA256)
        case = load_upload(path.name, path.read_bytes())
        if case.source_sha256 != expected:
            raise ValueError("Packaged case failed its source fingerprint check.")
        return replace(case, case_id=case_id, name=name)
    if case_id == "activsg2000":
        net, _ = load_activs(DEMO_CASE)
        _mark_generators(net)
        drawing = load_network(case_id)
        br = drawing.branches.copy()
        lookup = net._from_ppc_lookups["branch"].loc[br.source_row - 1]
        br["pp_table"], br["pp_index"] = lookup.element_type.to_numpy(), lookup.element.to_numpy(dtype=int)
        br["rating_basis"] = "mva"
        return _complete(case_id, name, SOURCE_SHA256, net, drawing.buses, br,
                         (drawing.coordinate_note, "MATPOWER 8.1. Rate A is continuous MVA. Rates B and C are unspecified.",
                          "Generator IDs are source rows. Additional units at a common regulated bus retain their schedules as fixed PQ injections in this benchmark."))
    if case_id in ("cigre_mv", "mv_oberrhein"):
        from .public_feeder import load_public_feeder

        feeder = load_public_feeder(case_id)
        drawing = feeder_network(feeder)
        br = drawing.branches.copy()
        br["pp_table"] = br.solver_element
        br["pp_index"] = br.branch_id.str.split(":").str[-1].astype(int)
        br["rating_basis"] = np.where(br.pp_table.eq("line"), "current", "transformer")
        return _complete(case_id, name, feeder.source_hash, feeder.net, drawing.buses, br,
                         (drawing.coordinate_note, feeder.source_mode, "Native branch ampacities and transformer ratings."))
    import pandapower as pp
    import pandapower.networks as pn

    factory = {"ieee14": pn.case14, "ieee24": pn.case24_ieee_rts, "ieee118": pn.case118,
               "pegase9241": pn.case9241pegase}[case_id]
    net = factory()
    path = Path(pp.pp_dir) / "networks" / "power_system_test_case_jsons" / (factory.__name__ + ".json")
    buses = _buses(net, net.bus.name.astype(int).to_numpy())
    if net.bus.geo.notna().all():
        buses[["x", "y"]] = [json.loads(point)["coordinates"] for point in net.bus.geo]
    rated = case_id == "ieee24"
    br = _native_branches(net, buses.set_index("pp_index").bus_id, rated)
    br["rating_basis"] = "mva"
    notes = ("Source bus numbers are shown. Branch IDs identify pandapower case elements. Coordinates are schematic.",
             "IEEE RTS normal MVA ratings. Emergency ratings unavailable." if rated else
             "Physical branch ratings are unverified for this benchmark. Thermal percentages are withheld.")
    if case_id == "pegase9241":
        notes = ("Fictitious European transmission equivalent. Bus and element identifiers are from the pandapower case. Coordinates are schematic.",
                 "Original asymmetric branch-terminal shunts are aggregated at buses. Opening a branch in the equivalent leaves these shunts in place. Branch current limits are unqualified for this conversion.",
                 "MATPOWER case description, remarks 1–2: https://matpower.org/docs/ref/matpower6.0/case9241pegase.html")
    return _complete(case_id, name, hashlib.sha256(path.read_bytes()).hexdigest(), net, buses, br,
                     notes)


def _from_tables(tables: dict[str, Any], frequency: float) -> tuple[Any, pd.DataFrame, pd.DataFrame]:
    from pandapower.converter import from_ppc

    source = tables["branch"]
    converted = source.copy()
    # A native impedance element needs a nonzero internal MVA base. Keep the
    # original MVA ratings in the source table for screening, including blanks.
    converted[converted[:, 5] == 0, 5] = tables["baseMVA"]
    ppc = {"version": "2", "baseMVA": tables["baseMVA"], "bus": tables["bus"], "gen": tables["gen"], "branch": converted}
    if "bus_name" in tables:
        ppc["bus_name"] = tables["bus_name"]
    net = from_ppc(ppc, f_hz=frequency)
    buses = _buses(net, tables["bus"][:, 0].astype(int))
    if not np.array_equal(buses.bus_id, buses.pp_index):
        raise ValueError("Bus order changed during editable case conversion.")
    lookup = net._from_ppc_lookups["branch"]
    br = pd.DataFrame({"source_row": np.arange(1, len(source) + 1), "from_bus": source[:, 0].astype(int),
                       "to_bus": source[:, 1].astype(int), "pp_table": lookup.element_type.to_numpy(),
                       "pp_index": lookup.element.to_numpy(dtype=int), "in_service": source[:, 10].astype(bool),
                       "rating_mva": np.where(source[:, 5] > 0, source[:, 5], np.nan),
                       "emergency_rating_mva": np.where(source[:, 6] > 0, source[:, 6], np.nan),
                       "rate_c_mva": np.where(source[:, 7] > 0, source[:, 7], np.nan), "rating_basis": "mva",
                       "kind": np.where((source[:, 8] != 0) | (source[:, 9] != 0), "Transformer", "Line")})
    br["branch_id"] = "branch:" + br.source_row.astype(str)
    for table_name, group in br.groupby("pp_table"):
        # The converter does not apply source status to impedance/transformer elements.
        net[table_name].loc[group.pp_index, "in_service"] = group.in_service.to_numpy()
    return net, buses, br


def load_upload(filename: str, data: bytes) -> AegCase:
    """Read a supported local data file into a new case and preserve its exact input digest."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_UPLOAD_BYTES:
        raise ValueError("Supply a non-empty input file of up to 8 MiB.")
    name = Path(filename).name
    return replace(_read_upload(name, data), source_data=data, source_filename=name)


def _read_upload(name: str, data: bytes) -> AegCase:
    ext = Path(name).suffix.lower()
    digest = hashlib.sha256(data).hexdigest()
    if ext == ".gz":
        unpacked_name = Path(name).stem
        if Path(unpacked_name).suffix.lower() not in (".m", ".raw", ".epc", ".aux"):
            raise ValueError("Select a gzip-compressed .m, .raw, .epc or supported .aux case.")
        try:
            with gzip.GzipFile(fileobj=BytesIO(data)) as stream:
                raw = stream.read(MAX_UPLOAD_BYTES + 1)
        except (EOFError, OSError) as exc:
            raise ValueError("Invalid gzip case data.") from exc
        case = load_upload(unpacked_name, raw)
        return AegCase(case.case_id, name, case.source_sha256, case.net, case.buses, case.branches, case.equipment,
                       (*case.notes, f"Source fingerprint identifies the expanded input. Compressed file SHA-256 {digest}."))
    if ext == ".aux":
        from .aeg_aux import load_aux

        return load_aux(name, data, digest)
    if ext == ".epc":
        from .aeg_epc import load_epc

        return load_epc(name, data, digest)
    if ext == ".raw":
        from .aeg_raw import load_raw

        return load_raw(name, data, digest)
    if ext != ".m":
        raise ValueError("Editable inputs include MATPOWER v2, supported PTI RAW/PSLF EPC, and the qualified public PowerWorld AUX. Other formats use Case workbench.")
    if digest == SOURCE_SHA256:
        base = load_demo("activsg2000")
        return AegCase("upload-" + digest, name, digest, base.net, base.buses, base.branches, base.equipment, base.notes)
    tables = read_matpower(data)
    net, buses, br = _from_tables(tables, 60.0)
    _mark_generators(net)
    return _complete("upload-" + digest, name, digest, net, buses, br,
                     ("MATPOWER v2 numeric AC data, 60 Hz conversion assumption. Bus numbers and one-based branch/generator rows are from the upload.",
                      "Branch RATE_A/B/C are source MVA ratings. Zero ratings are unspecified. Generator costs, OPF constraints and saved solution columns are outside the AC solve.",
                      "Demand and fixed shunts are bus aggregates. Transformer taps and phase shifts are fixed. Schematic coordinates are generated from connectivity."))
