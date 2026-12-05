"""Map a loaded public feeder onto its original buses, circuits, switches and routes."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .network_explorer import NetworkModel, OBERRHEIN_GEOGRAPHIC_SOURCES, _overview_positions

if TYPE_CHECKING:
    from .public_feeder import PublicFeeder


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
