"""Inspect a PSLF EPC text export and replay the recorded AC operating point on supported cases."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
import gzip
import hashlib
from io import StringIO
import json
from pathlib import Path
import re

import numpy as np

from .case_terminal_flows import source_terminal_flows
from .output_files import new_output


DEMO_EPC = Path(__file__).resolve().parent / "demo" / "pslf" / "Texas2000_June2016.epc.gz"
DEMO_SHA256 = "e47092c9fe3771eb6e877156e7689523963abe5710e1419cba7e484e0341f0a8"
DEMO_MATPOWER_SHA256 = "e3d7578f659ddfe13a0e9bd2ff6c8feba195c584d3ca554382ac968d6a2150a3"
STATE_VM_TOLERANCE_PU = 1e-4
STATE_VA_TOLERANCE_DEG = 0.01
STRUCTURAL_SECTIONS = {"bus", "branch", "transformer", "generator", "load", "shunt", "svd"}
ACCOUNTING_SECTIONS = {"area", "zone", "owner", "transaction"}


def _source_rows(data: bytes) -> tuple[dict, dict]:
    """Read declared EPC inventory and original quoted device keys without executing scripts."""
    counts, records = {}, {}
    section = ""
    for line in data.decode("latin1").splitlines():
        heading = re.match(r"^\s*([a-z][a-z 0-9_-]*?)\s+data\s*\[\s*(\d+)\s*\]", line, re.I)
        if heading:
            section = heading[1].strip().lower()
            if section in counts:
                raise ValueError(f"Duplicate EPC section {section}. Export a complete base case.")
            counts[section] = int(heading[2])
            records[section] = []
        elif section in STRUCTURAL_SECTIONS and re.match(r"^\s*[+-]?\d+\s+", line):
            fields = re.split(r"\s+:\s+", line.strip(), maxsplit=1)
            if len(fields) == 2:
                parts = [s.strip('"').rstrip() for s in re.findall(r'"[^"]*"|[^\s]+', fields[0])]
                values = re.findall(r'"[^"]*"|[^\s]+', fields[1])
                records[section].append((parts, values))
    if counts.get("bus", 0) == 0:
        raise ValueError("The reader requires a whole EPC case with counted bus records.")
    for section in STRUCTURAL_SECTIONS & counts.keys():
        if counts[section] != len(records[section]):
            raise ValueError(f"The {section} count differs from the original EPC records. "
                             "Use an EPC text export with counted sections and original bus/device IDs.")
    return counts, records


def _validate_rows(network, records: dict) -> tuple[list[dict], list[dict], list[str]]:
    """Match the converted table ordering against original bus IDs, line sections and circuit IDs."""
    problems = []
    buses = []
    for source, converted in zip(records["bus"], network.buses, strict=True):
        key, values = source
        number = int(key[0])
        if (number != converted["id"] or len(values) < 4 or float(key[2]) != converted["base_kv"]
                or not np.allclose([float(values[2]), float(values[3])], [converted["vm"], converted["va"]],
                                   rtol=0, atol=1e-10)):
            raise ValueError("PowerIO bus identity, voltage base or saved voltage differs from the EPC source.")
        buses.append({"bus_id": number, "name": key[1], "nominal_kv": float(key[2]), "kind": converted["kind"],
                      "source_voltage_pu": float(values[2]), "source_angle_deg": float(values[3])})
    branches = []
    source_rows = [(kind, record) for kind in ("branch", "transformer") for record in records.get(kind, [])]
    for (kind, (key, fields)), parsed in zip(source_rows, network.branches, strict=True):
        terminals = (int(key[0]), int(key[3]))
        status = int(fields[0])
        if terminals != (parsed["from_id"], parsed["to_id"]) or status not in (0, 1) or bool(status) != parsed["in_service"]:
            raise ValueError("The EPC branch terminals or status disagree with the converted circuit.")
        section = int(key[7]) if kind == "branch" else None
        if section not in (None, 1):
            problems.append("Multi-section branches need native reconciliation.")
        if kind == "transformer" and int(fields[1]) != 1:
            problems.append("Transformer types outside the two-winding fixed-state study require native review.")
        rating = parsed["rate_a"]
        branches.append({"from_bus": terminals[0], "to_bus": terminals[1], "circuit_id": key[6],
                         "section": section, "kind": kind, "in_service": bool(status),
                         "rate_a_mva": float(rating) if rating is not None and np.isfinite(rating) else None})
    ids = [(b["kind"], b["from_bus"], b["to_bus"], b["circuit_id"], b["section"]) for b in branches]
    if len(set(ids)) != len(ids) or len(set(b["bus_id"] for b in buses)) != len(buses):
        raise ValueError("Ambiguous bus or circuit identifiers in the EPC source.")
    for _, values in records.get("load", []):
        if len(values) < 7 or any(float(x) != 0 for x in values[3:7]):
            problems.append("Voltage-dependent or unspecified load components require native review.")
    return buses, branches, problems


def _replay(network, report: dict, frequency_hz: float) -> None:
    """Solve one fixed-control snapshot and compare energized bus magnitudes and relative angles."""
    import pandapower as pp
    from pandapower.converter import from_ppc

    replay = report["replay"]
    case = network.to_ppc()
    bus, gen = case["bus"], case["gen"]
    bus_ids = bus[:, 0].astype(int)
    source = dict(zip(bus_ids, bus[:, 7], strict=True))
    # PowerIO 0.12.5 defaults Vg to 1 pu for EPC. This study explicitly holds regulated buses
    # at the recorded solution when replaying that same snapshot.
    gen[:, 5] = [source[int(bus_id)] for bus_id in gen[:, 0]]
    net = from_ppc(case, f_hz=frequency_hz)
    if not np.array_equal(net.bus.index, bus_ids) or len(net.ext_grid) != 1:
        raise ValueError("The conversion changed the bus IDs or reference-bus inventory.")
    try:
        pp.runpp(net, algorithm="nr", init="dc", numba=False, max_iteration=50, tolerance_mva=1e-8,
                 calculate_voltage_angles=True, enforce_q_lims=False, run_control=False)
    except pp.LoadflowNotConverged:
        replay["status"] = "nonconverged"
        return
    voltage = net.res_bus.loc[bus_ids, ["vm_pu", "va_degree"]].to_numpy()
    if not net.converged or not np.isfinite(voltage).all():
        replay["status"] = "incomplete_solution"
        return
    # Reference both phase-angle vectors to the same original slack bus.
    ref = int(np.flatnonzero(bus_ids == net.ext_grid.bus.iloc[0])[0])
    delta = (voltage[:, 1] - voltage[ref, 1]) - (bus[:, 8] - bus[ref, 8])
    vm_error = float(np.abs(voltage[:, 0] - bus[:, 7]).max())
    va_error = float(np.abs((delta + 180) % 360 - 180).max())
    matched = vm_error <= STATE_VM_TOLERANCE_PU and va_error <= STATE_VA_TOLERANCE_DEG
    replay.update(status="source_bus_state_matched" if matched else "source_bus_state_mismatch",
                  solver_version=pp.__version__, max_vm_error_pu=vm_error, max_angle_error_deg=va_error,
                  min_vm_pu=float(voltage[:, 0].min()), max_vm_pu=float(voltage[:, 0].max()))
    for row, (vm, va) in zip(report["buses"], voltage, strict=True):
        row.update(replay_voltage_pu=float(vm), replay_angle_deg=float(va))
    flows = source_terminal_flows(net, report["branches"])
    for branch, (pf, qf, pt, qt) in zip(report["branches"], flows, strict=True):
        peak = float(max(np.hypot(pf, qf), np.hypot(pt, qt)))
        rate = branch["rate_a_mva"]
        branch.update(replay_from_mw=float(pf), replay_from_mvar=float(qf),
                      replay_to_mw=float(pt), replay_to_mvar=float(qt), replay_max_terminal_mva=peak,
                      replay_loading_percent=(100 * peak / rate) if rate and rate > 0 else None)


def inspect_epc(path: Path, *, replay: bool = False, frequency_hz: float = 60.0) -> dict:
    """Inspect source-identified buses and circuits; optionally replay an eligible solved static EPC."""
    import powerio

    path = Path(path)
    if not path.name.lower().endswith((".epc", ".epc.gz")):
        raise ValueError("Select a full PSLF .epc or .epc.gz text export.")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("Frequency in Hz must be finite and positive.")
    data = gzip.decompress(path.read_bytes()) if path.suffix.lower() == ".gz" else path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if path.resolve() == DEMO_EPC.resolve() and digest != DEMO_SHA256:
        raise ValueError("Packaged Texas2000 EPC differs from the published case fingerprint.")
    counts, records = _source_rows(data)
    module = powerio.parse(data, format="pslf", name="source.epc")
    network = module.value
    try:
        buses, branches, problems = _validate_rows(network, records)
        devices = [
            {"kind": kind, "bus_id": int(key[0]), "device_id": key[3], "source_status": int(fields[0])}
            for kind in ("generator", "load", "shunt", "svd") for key, fields in records.get(kind, [])
        ]
    except (IndexError, KeyError) as exc:
        raise ValueError("Unsupported EPC column layout. Export a whole counted case with source device IDs.") from exc
    if powerio.__version__ != "0.12.5":
        problems.append("The snapshot replay is qualified with PowerIO 0.12.5.")

    diagnostics = [str(d) for d in module.diagnostics]
    for d in module.diagnostics:
        text = str(d).split(": ", 1)[-1].lower()
        # Ignoring whole sections can change a study even if the reader labels a diagnostic as a remark.
        retained = d.code == "READ.PSLF.RETAINED_SOURCE_ONLY" and (
            text.startswith("pslf controlled shunts (svd data) reduced to fixed shunts") or
            any(text.startswith(s + " data:") for s in ACCOUNTING_SECTIONS))
        if not retained:
            problems.append(str(d))
    unsupported = [k for k, n in counts.items() if n and k not in STRUCTURAL_SECTIONS | ACCOUNTING_SECTIONS]
    if unsupported:
        problems.append("Unsupported populated EPC sections: " + ", ".join(unsupported))
    expected = (counts.get("generator", 0), counts.get("load", 0), counts.get("shunt", 0) + counts.get("svd", 0))
    if expected != (network.n_generators, network.n_loads, network.n_shunts):
        problems.append("Converted generator, load or shunt count differs from the source.")
    if (network.n_islands != 1 or len(network.reference_bus_indices()) != 1
            or any(b["kind"] not in {"PQ", "PV", "REF"} for b in buses)):
        problems.append("Replay requires one energized island and one reference bus.")
    if any(not item["in_service"] for item in [*network.loads, *network.shunts]):
        problems.append("PowerIO's PYPOWER aggregation includes offline loads or shunts; replay is blocked.")
    if any(not b["in_service"] for b in branches):
        problems.append("This replay has only been checked with in-service branches.")
    if any(b["source_voltage_pu"] <= 0 or not np.isfinite([b["source_voltage_pu"], b["source_angle_deg"]]).all()
           for b in buses):
        problems.append("A complete solved EPC bus state is required.")
    report = {
        "format": "PSLF EPC", "source_sha256": digest, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reader": "PowerIO", "reader_version": powerio.__version__, "case_sections": counts,
        "summary": {"bus_count": len(buses), "branch_count": len(branches), "line_count": counts.get("branch", 0),
                    "transformer_count": counts.get("transformer", 0), "generator_count": network.n_generators,
                    "load_count": network.n_loads, "shunt_count": network.n_shunts, "base_mva": network.base_mva},
        "diagnostics": diagnostics, "replay_limitations": list(dict.fromkeys(problems)),
        "replay": {"status": "not_requested", "solver": "pandapower Newton–Raphson", "frequency_hz": frequency_hz,
                   "vm_tolerance_pu": STATE_VM_TOLERANCE_PU, "relative_angle_tolerance_deg": STATE_VA_TOLERANCE_DEG,
                   "study": "Saved-state replay. Regulated bus magnitudes, taps, shunts and schedules held fixed. "
                            "Automatic control actions, redispatch and reactive limit switching disabled."},
        "buses": buses, "branches": branches, "devices": devices,
    }
    if replay:
        if problems:
            report["replay"]["status"] = "unsupported_for_replay"
        else:
            _replay(network, report, frequency_hz)
    return report


def compare_demo_terminals(report: dict, companion: Path) -> dict:
    """Compare the original June 2016 MATPOWER export's four terminal flows to the EPC replay."""
    payload = gzip.decompress(companion.read_bytes()) if companion.suffix.lower() == ".gz" else companion.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if report["source_sha256"] != DEMO_SHA256 or digest != DEMO_MATPOWER_SHA256:
        raise ValueError("This check requires the original same-release June 2016 EPC and MATPOWER exports.")
    if report["replay"]["status"] != "source_bus_state_matched":
        raise ValueError("An accepted bus-state replay is required for the independent terminal check.")
    text = payload.decode("ascii").replace("\r", "")
    table = re.search(r"^mpc\.branch = \[\n(.*?)^\];", text, re.M | re.S)
    if table is None:
        raise ValueError("The published terminal flow table is missing.")
    reference = np.loadtxt(StringIO(table[1]))
    ordered = defaultdict(deque)
    for branch in report["branches"]:
        ordered[(branch["from_bus"], branch["to_bus"])].append(branch)
    errors = []
    for row in reference:
        key = (int(row[0]), int(row[1]))
        if not ordered[key]:
            raise ValueError("Extra MATPOWER circuit or inconsistent terminal orientation.")
        branch = ordered[key].popleft()
        measured = [branch[key] for key in ("replay_from_mw", "replay_from_mvar", "replay_to_mw", "replay_to_mvar")]
        errors.append(np.abs(row[13:17] - measured))
    if any(ordered.values()):
        raise ValueError("MATPOWER export is missing one or more EPC circuits.")
    maxima = np.max(errors, axis=0)
    return {"source_sha256": digest, "circuits_compared": len(errors), "absolute_tolerance_mw_or_mvar": 0.05,
            "matched": bool(np.isfinite(maxima).all() and maxima.max() <= 0.05),
            "maximum_absolute_error": dict(zip(("from_mw", "from_mvar", "to_mw", "to_mvar"), maxima.tolist()))}


def main() -> None:
    """Inspect an original full case or published example and create a new JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=DEMO_EPC)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--compare-demo-matpower", type=Path, help="Check all terminals against the original companion .m file.")
    parser.add_argument("--frequency-hz", type=float, default=60.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_epc(args.path, replay=args.replay or args.compare_demo_matpower is not None,
                         frequency_hz=args.frequency_hz)
    if args.compare_demo_matpower is not None:
        report["companion_check"] = compare_demo_terminals(report, args.compare_demo_matpower)
    with new_output(args.output) as path:
        path.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "replay": report["replay"], "output": str(args.output)}))
    if ((args.replay and report["replay"]["status"] != "source_bus_state_matched")
            or report.get("companion_check", {}).get("matched") is False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
