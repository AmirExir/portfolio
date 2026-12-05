"""Connect the vendor readers to the case workbench and draw a source-identified neighborhood."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


FORMATS = {"epc": "GE PSLF · EPC", "pwb": "PowerWorld · PWB", "aux": "PowerWorld · AUX", "olx": "ASPEN OneLiner · OLX"}
DEMO_NAMES = {"epc": "Texas2000 · June 2016", "pwb": "Texas2000 · June 2016",
              "aux": "ACTIVSg2000 · February 2018", "olx": "Synthetic four-bus example"}
ASPEN_DEMO = Path(__file__).resolve().parent / "demo" / "formats" / "aspen_sample.olx"
MAX_UPLOAD = 32 * 1024 * 1024


def inspect_case(fmt: str, path: Path | None = None, *, replay: bool = False, frequency_hz: float = 60.0) -> dict:
    """Inspect the selected file or public example, optionally solving a supported static state."""
    if fmt not in FORMATS or (path is not None and path.suffix.lower() != "." + fmt):
        raise ValueError("Choose a complete case with the selected file extension.")
    if replay and fmt == "olx":
        raise ValueError("The ASPEN OLX inspection covers source topology and equipment records only.")
    if fmt == "epc":
        from .pslf_case import DEMO_EPC, DEMO_SHA256, compare_demo_terminals, inspect_epc
        report = inspect_epc(path or DEMO_EPC, replay=replay, frequency_hz=frequency_hz)
        if report["source_sha256"] == DEMO_SHA256 and report["replay"]["status"] == "source_bus_state_matched":
            companion = DEMO_EPC.parent.parent / "powerworld" / "Texas2000_June2016.m.gz"
            report["companion_check"] = compare_demo_terminals(report, companion)
        return report
    if fmt in {"aux", "pwb"}:
        from .powerworld_case import DEMO_AUX, solve_powerworld_aux
        from .powerworld_io import inspect_powerworld
        if replay:
            if fmt == "pwb":
                from .powerworld_case import solve_public_pwb
                return solve_public_pwb(path)
            return solve_powerworld_aux(path)
        return inspect_powerworld(path or (DEMO_AUX if fmt == "aux" else None))
    from .aspen_case import inspect_olx
    case = inspect_olx((path or ASPEN_DEMO).read_bytes())
    # DataFrame.to_json maps blank source values to JSON null, including nullable integer IDs.
    return {
        "format": "ASPEN OneLiner OLX", "version": case.version, "source_sha256": case.source_sha256,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "mode": "Source model inspection",
        "summary": {"bus_count": len(case.buses), "branch_count": len(case.branches), "base_mva": case.base_mva},
        "source_record_counts": case.inventory, "inventory_only": case.inventory_only,
        "buses": json.loads(case.buses.to_json(orient="records", double_precision=15)),
        "branches": json.loads(case.branches.to_json(orient="records", double_precision=15)),
    }


def inspect_upload(fmt: str, data: bytes, *, replay: bool, frequency_hz: float) -> dict:
    """Process a private instance's selection using a temporary file that carries no user-supplied name."""
    if fmt not in FORMATS or not 0 < len(data) <= MAX_UPLOAD:
        raise ValueError("Select a nonempty supported case of up to 32 MiB.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / f"case.{fmt}"
        path.write_bytes(data)
        return inspect_case(fmt, path, replay=replay, frequency_hz=frequency_hz)


def circuit_neighborhood(buses: pd.DataFrame, branches: pd.DataFrame, center: int | str) -> tuple[str, pd.DataFrame, int]:
    """Draw immediate physical neighbors using original IDs and retain separate parallel source circuits."""
    known = buses.set_index("bus_id", verify_integrity=True)
    if center not in known.index:
        raise ValueError("The selected bus is absent from the source inventory.")
    if not branches.empty:
        incident = branches[branches.from_bus.eq(center) | branches.to_bus.eq(center)]
        neighbors = list(dict.fromkeys([*incident.from_bus, *incident.to_bus]))
        neighbors = [bus for bus in neighbors if bus != center]
    else:
        neighbors = []
    visible = [center, *neighbors[:24]]
    if not set(visible).issubset(known.index):
        raise ValueError("A displayed circuit terminal is absent from the bus inventory.")
    inside = (branches[branches.from_bus.isin(visible) & branches.to_bus.isin(visible)]
              if not branches.empty else branches)
    graph = ['graph grid {', 'graph [overlap=false, rankdir=LR, bgcolor="transparent"];',
             'node [shape=box, style=filled, fillcolor="#edf4ee", color="#547363", fontname="Helvetica"];']
    # Internal DOT node keys never serve as electrical bus IDs. Quote every source label.
    keys = {bus: f"n{i}" for i, bus in enumerate(visible)}
    for bus in visible:
        row = known.loc[bus]
        number = row.get("bus_number", bus)
        number = number if pd.notna(number) and number != 0 else bus
        kv = row.get("nominal_kv")
        name = row.get("name")
        pieces = [f"Bus {number}"]
        if pd.notna(name) and name and str(name) != str(number):
            pieces.append(str(name))
        if pd.notna(kv):
            pieces.append(f"{kv:g} kV")
        title = json.dumps("\n".join(pieces), ensure_ascii=False)
        graph.append(f'{keys[bus]} [label={title}, penwidth={3 if bus == center else 1}];')
    for row in inside.to_dict("records"):
        state = row.get("status")
        if not state and row.get("in_service") is not None:
            state = "In service" if row["in_service"] else "Out of service"
        open_circuit = str(state).lower() in {"open", "out of service", "disconnected"}
        color = "#b34b3f" if open_circuit else ("#507c68" if state not in (None, "Unknown") else "#707a82")
        edge_id = row.get("circuit_id")
        if edge_id is None:
            edge_id = f"reader #{row['reader_uid']}" if "reader_uid" in row else row.get("branch_id", "")
        label = json.dumps(f"{row.get('kind', 'Circuit')} {edge_id}".strip(), ensure_ascii=False)
        graph.append(f'{keys[row["from_bus"]]} -- {keys[row["to_bus"]]} [label={label}, color="{color}", '
                     f'style={"dashed" if open_circuit else "solid"}];')
    graph.append("}")
    return "\n".join(graph), inside, len(neighbors)
