"""Source-keyed equipment spreadsheets and terminal-oriented readings for the AEGLab desk."""
from __future__ import annotations

import pandas as pd

from .aeg_workspace import Workspace


def spreadsheet_csv(records: pd.DataFrame) -> bytes:
    """Export records with numeric values intact and untrusted text treated as spreadsheet text."""
    data = records.copy()
    for column in data.select_dtypes(include=["object", "string"]):
        data[column] = data[column].map(lambda value: "'" + value if isinstance(value, str)
                                        and value.lstrip().startswith(("=", "+", "-", "@")) else value)
    return data.to_csv(index=False).encode("utf-8")


def network_sheet(ws: Workspace, group: str) -> pd.DataFrame:
    """Join the active AC report to a complete source inventory, retaining offline and unassessed records."""
    inventory = ws.working_equipment(include_readings=group not in ("Buses", "Branches"))
    report = ws.report
    if group == "Buses":
        data = ws.case.buses.drop(columns=["x", "y"], errors="ignore").copy()
        rows = report["buses"] if report else []
        fields = ["vm_pu", "angle_degree", "voltage_status"]
    elif group == "Branches":
        data = ws.case.branches.drop(columns=["route_lonlat"], errors="ignore").copy()
        data["equipment_id"] = data.branch_id
        rows = report["branches"] if report else []
        fields = ["p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar", "loading_percent",
                  "connection_status", "thermal_status", "rating_type", "rating_mva", "rating_ka", "rating_basis"]
        data = data.rename(columns={"rating_mva": "source_rating_mva", "rating_ka": "source_rating_ka",
                                    "rating_basis": "source_rating_basis"})
    else:
        data = inventory[inventory.pp_table.eq(group)].copy()
        rows, fields = [], []

    # The source and working service flags refer to the editable base. Outages belong to the selected report.
    working = inventory.set_index("equipment_id")
    if group in ("Buses", "Branches"):
        data["name"] = data.equipment_id.map(working["name"])
    data["source_in_service"] = data.equipment_id.map(working.source_in_service)
    data["working_in_service"] = data.equipment_id.map(working.in_service)
    data = data.drop(columns=["in_service"], errors="ignore")
    if rows:
        readings = pd.DataFrame(rows).set_index("equipment_id", verify_integrity=True)
        for field in fields:
            data[field] = data.equipment_id.map(readings[field])
    else:
        for field in fields:
            data[field] = pd.NA
    if group == "Buses":
        invalid = data.voltage_status.isin(["Unsupplied", "Unavailable", "Out of service"])
        data.loc[invalid, ["vm_pu", "angle_degree"]] = pd.NA
        data["voltage_kv"] = pd.to_numeric(data.vm_pu) * data.nominal_kv
    return data


def matching_records(data: pd.DataFrame, query: str) -> pd.DataFrame:
    """Search literal equipment IDs, source names and terminal bus numbers."""
    if not query.strip():
        return data
    mask = pd.Series(False, index=data.index)
    for field in ("equipment_id", "name", "bus_id", "from_bus", "to_bus", "kind", "circuit_id", "source_device_id"):
        if field in data:
            mask |= data[field].astype("string").str.contains(query.strip(), case=False, regex=False, na=False)
    return data[mask]


def bus_terminals(branches: pd.DataFrame, bus: int) -> pd.DataFrame:
    """List each incident terminal with signed powers entering the circuit at this bus."""
    records = []
    for end, other in [("from", "to"), ("to", "from")]:
        at_bus = branches[branches[end + "_bus"].eq(bus)]
        if not at_bus.empty:
            records.append(at_bus.rename(columns={other + "_bus": "remote_bus", "p_" + end + "_mw": "terminal_mw",
                                                  "q_" + end + "_mvar": "terminal_mvar"}).assign(terminal=end))
    fields = ["equipment_id", "kind", "terminal", "remote_bus", "terminal_mw", "terminal_mvar", "loading_percent",
              "connection_status", "thermal_status", "working_in_service"]
    if not records:
        return pd.DataFrame(columns=fields)
    return pd.concat(records).sort_index(kind="stable")[fields].reset_index(drop=True)
