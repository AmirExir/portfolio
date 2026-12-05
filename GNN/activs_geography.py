"""Rebuild the synthetic ACTIVSg2000 bus-to-station coordinate sidecar from pinned public data."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import StringIO
from pathlib import Path
import re
from typing import Iterator

import numpy as np
import pandas as pd

from .activs_source import SOURCE_SHA256


AUX_SHA256 = "4cfa04232705f058f73e616452e732fe240c0bf8354ca63d4f533f86a2085cdc"
DEMO_CASE = Path(__file__).resolve().parent / "demo" / "ieee" / "case_ACTIVSg2000.m"
STATION_FILE = DEMO_CASE.with_name("activsg2000_station_coordinates.csv")


def matpower_topology(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read original bus/branch tables and bus names from the byte-verified MATPOWER release."""
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
        raise ValueError("The explorer requires the pinned MATPOWER 8.1 ACTIVSg2000 case.")
    source = contents.decode("utf-8")
    tables = []
    for table in ("bus", "branch"):
        match = re.search(r"^mpc\." + table + r" = \[\n(.*?)^\];", source, re.M | re.S)
        if match is None:
            raise ValueError(f"Missing MATPOWER table {table}.")
        tables.append(np.loadtxt(StringIO(match[1].replace(";", ""))))
    bus, branch = tables
    block = re.search(r"^mpc\.bus_name = \{\n(.*?)^\};", source, re.M | re.S)
    if block is None:
        raise ValueError("Missing MATPOWER bus names.")
    names = [name.replace("''", "'") for name in re.findall(r"^\s*'(.*)';\s*$", block[1], re.M)]
    buses = pd.DataFrame({"bus_id": bus[:, 0].astype(int), "name": names, "nominal_kv": bus[:, 9],
                          "in_service": bus[:, 1] != 4})
    branches = pd.DataFrame({"source_row": np.arange(1, len(branch) + 1), "from_bus": branch[:, 0].astype(int),
                             "to_bus": branch[:, 1].astype(int), "rating_mva": branch[:, 5],
                             "kind": np.where(branch[:, 8] != 0, "Transformer", "Line"),
                             "in_service": branch[:, 10] == 1})
    return buses, branches


def _aux_records(source: str, table: str) -> Iterator[dict[str, str]]:
    """Read quoted, whitespace-delimited records from the approved AUX table blocks."""
    for columns, body in re.findall(r"^DATA \(" + table + r",\s*\[([^\]]+)\]\)\s*\{([^}]+)\}",
                                    source, re.M):
        fields = [key.strip() for key in columns.split(",")]
        for row in body.strip().splitlines():
            values = [quoted or plain for quoted, plain in re.findall(r'"([^"]*)"|([^\s"]+)', row)]
            yield dict(zip(fields, values, strict=True))


def extract_coordinates(matpower: Path, aux: Path) -> pd.DataFrame:
    """Validate complete bus and branch identity across releases before transferring station coordinates."""
    buses, branches = matpower_topology(matpower)
    contents = aux.read_bytes()
    if hashlib.sha256(contents).hexdigest() != AUX_SHA256:
        raise ValueError("The geographic companion must match the pinned ACTIVSg2000 AUX hash.")
    source = contents.decode("latin1").replace("\r", "")
    aux_buses = pd.DataFrame(_aux_records(source, "Bus"))
    aux_buses.index = aux_buses.BusNum.astype(int)
    coords = aux_buses.reindex(buses.bus_id)
    if (set(aux_buses.index) != set(buses.bus_id) or len(coords) != len(aux_buses)
            or not np.array_equal(coords.BusName, buses.name)
            or not np.allclose(coords.BusNomVolt.astype(float), buses.nominal_kv, rtol=0, atol=1e-5)):
        raise ValueError("AUX bus IDs, names or nominal voltages disagree with the electrical case.")
    # Check oriented endpoints, circuit multiplicities and source equipment types independently of row order.
    topology = Counter((r.from_bus, r.to_bus, r.kind) for r in branches.itertuples())
    aux_topology = Counter((int(r["BusNum"]), int(r["BusNum:1"]), r["BranchDeviceType"])
                           for r in _aux_records(source, "Branch"))
    if aux_topology != topology:
        raise ValueError("AUX circuit terminals, parallel counts or equipment types disagree with MATPOWER.")
    stations = pd.DataFrame(_aux_records(source, "Substation"))
    stations.index = stations.SubNum.astype(int)
    station_ids = coords.SubNum.astype(int).to_numpy()
    if len(stations) != 1250 or not stations.index.is_unique or set(stations.index) != set(station_ids):
        raise ValueError("Ambiguous or incomplete synthetic substation IDs.")
    locations = stations.loc[station_ids, ["Latitude", "Longitude"]].astype(float).to_numpy()
    if (not np.allclose(locations, coords[["Latitude:1", "Longitude:1"]].astype(float), rtol=0, atol=1e-6)
            or not np.isfinite(locations).all()
            or not np.all((locations[:, 0] > 25) & (locations[:, 0] < 37)
                          & (locations[:, 1] > -107) & (locations[:, 1] < -93))):
        raise ValueError("Station coordinates are incomplete or disagree with bus geography.")
    return pd.DataFrame({"bus_id": buses.bus_id, "station_id": station_ids,
                         "lat": locations[:, 0], "lon": locations[:, 1]})


def main() -> None:
    """Write a reproducible coordinate export from a local copy of the published AUX and MATPOWER files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aux", type=Path)
    parser.add_argument("--matpower", default=DEMO_CASE, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    extract_coordinates(args.matpower, args.aux).to_csv(args.output, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
