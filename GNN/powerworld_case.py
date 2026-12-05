"""Replay the February 2018 synthetic ACTIVSg2000 PowerWorld case from its original AUX."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .activs_geography import AUX_SHA256, _aux_records
from .case_terminal_flows import source_terminal_flows
from .output_files import new_output


DEMO_AUX = Path(__file__).resolve().parent / "demo" / "powerworld" / "ACTIVSg2000-2018.aux.gz"
SOURCE_URL = "https://github.com/victoriahunt/test/blob/dcbbf4969d3d2882299d85ac322b3a26c9a182d4/ACTIVSg2000.aux"
MAX_AUX_BYTES = 8 * 1024 * 1024
Q_LIMIT_TOL_MVAR = 0.001


def _source(path: Path) -> str:
    if path.stat().st_size > MAX_AUX_BYTES:
        raise ValueError("File exceeds the size of the qualified public AUX case.")
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rb") as stream:
            data = stream.read(MAX_AUX_BYTES + 1)
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != AUX_SHA256:
        raise ValueError("The AC replay requires the exact February 2018 public ACTIVSg2000 AUX. "
                         "Use the inventory command for a different PWB or AUX.")
    return data.decode("latin1").replace("\r", "")


def _ppc(tables: dict[str, pd.DataFrame]) -> tuple[dict, int]:
    """Project this pinned fixed-control operating point into per-bus AC power-flow equations."""
    buses, branches, units, loads, shunts = (tables[k] for k in ("Bus", "Branch", "Gen", "Load", "Shunt"))
    bus = np.zeros((len(buses), 13))
    bus[:, 0] = buses.BusNum.astype(int)
    bus[:, 1] = 1  # Load buses, including generators held at a recorded reactive limit.
    online_loads = loads.loc[loads.LoadStatus.eq("Closed")]
    for index, key in ((2, "LoadSMW"), (3, "LoadSMVR")):
        total = online_loads[key].astype(float).groupby(online_loads.BusNum).sum()
        bus[:, index] = buses.BusNum.map(total).fillna(0)  # No online load record at these buses.
    online_shunts = shunts.loc[shunts.SSStatus.eq("Closed")]
    nominal_mvar = online_shunts.SSNMVR.astype(float).groupby(online_shunts.BusNum).sum()
    bus[:, 5] = buses.BusNum.map(nominal_mvar).fillna(0)
    for index, key in ((6, "AreaNum"), (7, "BusPUVolt"), (8, "BusAngle"), (9, "BusNomVolt"), (10, "ZoneNum")):
        bus[:, index] = buses[key].astype(float)
    # PPC requires these two OPF fields. A power-flow replay applies no voltage-limit classification.
    bus[:, 11:13] = (1.5, 0.5)

    online_units = units.loc[units.GenStatus.eq("Closed")].copy()
    fields = ["GenMWSetPoint", "GenMvrSetPoint", "GenMVRMax", "GenMVRMin", "GenVoltSet",
              "GenMVABase", "GenMWMax", "GenMWMin"]
    numeric = online_units[fields].astype(float)
    groups = numeric.groupby(online_units.BusNum.astype(int), sort=True)
    if groups.GenVoltSet.nunique().max() != 1 or not online_units.GenRegNum.eq(online_units.BusNum).all():
        raise ValueError("The case requires separate voltage controllers or remote regulation.")
    # Online co-located units share one terminal and voltage target. Preserve their source records in the report.
    generators = groups.sum()
    generators["GenVoltSet"] = groups.GenVoltSet.first()
    gen = np.zeros((len(generators), 21))
    gen[:, 0] = generators.index
    gen[:, 1:7] = generators[fields[:6]].to_numpy()
    gen[:, 7] = 1
    gen[:, 8:10] = generators[fields[6:]].to_numpy()
    limited = np.isclose(gen[:, 2], gen[:, 3], rtol=0, atol=Q_LIMIT_TOL_MVAR) | np.isclose(
        gen[:, 2], gen[:, 4], rtol=0, atol=Q_LIMIT_TOL_MVAR)
    bus[np.isin(bus[:, 0], gen[~limited, 0]), 1] = 2
    bus[buses.BusSlack.str.strip().eq("YES"), 1] = 3

    transformer = branches.BranchDeviceType.eq("Transformer")
    branch = np.zeros((len(branches), 13))
    branch[:, :2] = branches[["BusNum", "BusNum:1"]].astype(int)
    for index, key in ((2, "LineR"), (3, "LineX"), (4, "LineC")):
        # Transformer fields marked ":1" use the transformer base, 100 MVA on every row of this case.
        branch[:, index] = branches[key].where(~transformer, branches[key + ":1"]).astype(float)
    branch[:, 5:8] = branches[["LineAMVA", "LineAMVA:1", "LineAMVA:2"]].astype(float)
    branch[transformer, 8] = branches.loc[transformer, "LineTap:1"].astype(float)
    branch[transformer, 9] = branches.loc[transformer, "LinePhase"].astype(float)
    branch[:, 10] = branches.LineStatus.eq("Closed")
    branch[:, 11:13] = (-360, 360)
    return {"version": "2", "baseMVA": 100.0, "bus": bus, "gen": gen, "branch": branch}, int(limited.sum())


def _terminal_flows(ppc: dict, voltage: np.ndarray) -> np.ndarray:
    """Compute complex MVA entering both ends of each source circuit from archived phasors."""
    branch = ppc["branch"]
    # The hash-qualified source has unity tap, zero phase and zero shunt conductance.
    if not np.isin(branch[:, 8], [0, 1]).all() or np.any(branch[:, 9]):
        raise ValueError("This replay expects fixed unity taps and zero phase shifts.")
    bus_index = pd.Index(ppc["bus"][:, 0].astype(int))
    f, t = (bus_index.get_indexer(branch[:, index].astype(int)) for index in (0, 1))
    if min(f.min(), t.min()) < 0:
        raise ValueError("A source circuit references an unknown bus.")
    series_y = 1 / (branch[:, 2] + 1j * branch[:, 3])
    terminal_y = series_y + .5j * branch[:, 4]
    currents = np.column_stack([terminal_y * voltage[f] - series_y * voltage[t],
                                terminal_y * voltage[t] - series_y * voltage[f]])
    return 100 * np.column_stack([voltage[f], voltage[t]]) * np.conj(currents)


def solve_powerworld_aux(path: Path | None = None) -> dict:
    """Read the qualified public AUX directly and solve its recorded steady state at fixed control modes."""
    import pandapower as pp
    from pandapower.converter import from_ppc

    source = _source(Path(path) if path is not None else DEMO_AUX)
    tables = {key: pd.DataFrame(_aux_records(source, key)) for key in ("Bus", "Branch", "Gen", "Load", "Shunt")}
    ppc, limited = _ppc(tables)
    bus, branch = ppc["bus"], ppc["branch"]
    net = from_ppc(ppc, f_hz=60)
    pp.runpp(net, algorithm="nr", init="dc", tolerance_mva=1e-8, max_iteration=50, numba=False,
             calculate_voltage_angles=True, enforce_q_lims=False, run_control=False)
    if not net.converged or not net.bus.index.equals(pd.Index(bus[:, 0].astype(int))):
        raise ValueError("PowerWorld AUX conversion or AC convergence check failed.")
    vm = net.res_bus.vm_pu.to_numpy()
    va = net.res_bus.va_degree.to_numpy()
    if not np.isfinite(np.column_stack((vm, va))).all() or (vm <= 0).any():
        raise ValueError("PowerWorld AUX replay returned incomplete bus voltages.")
    endpoints = [{"from_bus": int(f), "to_bus": int(t)} for f, t in branch[:, :2]]
    terms = source_terminal_flows(net, endpoints)
    archived = _terminal_flows(ppc, bus[:, 7] * np.exp(1j * np.deg2rad(bus[:, 8])))
    source_flow = np.column_stack([archived[:, 0].real, archived[:, 0].imag, archived[:, 1].real, archived[:, 1].imag])
    delta = np.abs(terms - source_flow)
    p_error = float(delta[:, (0, 2)].max())
    q_error = float(delta[:, (1, 3)].max())
    vm_error = float(np.abs(vm - bus[:, 7]).max())
    va_error = float(np.abs(va - bus[:, 8]).max())
    if not np.isfinite(terms).all() or vm_error > 1e-5 or va_error > 1e-4 or p_error > 0.002 or q_error > 0.03:
        raise ValueError(f"PowerWorld AUX replay exceeds its regression envelope: "
                         f"{vm_error:g} pu, {va_error:g} deg, {p_error:g} MW, {q_error:g} Mvar.")
    buses = pd.DataFrame({"bus_id": bus[:, 0].astype(int), "name": tables["Bus"].BusName,
                          "nominal_kv": bus[:, 9], "source_voltage_pu": bus[:, 7], "voltage_pu": vm,
                          "source_angle_deg": bus[:, 8], "angle_deg": va})
    branches = pd.DataFrame({"from_bus": branch[:, 0].astype(int), "to_bus": branch[:, 1].astype(int),
                             "circuit_id": tables["Branch"].LineCircuit, "kind": tables["Branch"].BranchDeviceType,
                             "in_service": branch[:, 10].astype(bool), "rating_a_mva": branch[:, 5],
                             "p_from_mw": terms[:, 0], "q_from_mvar": terms[:, 1],
                             "p_to_mw": terms[:, 2], "q_to_mvar": terms[:, 3]})
    if branches.duplicated(["from_bus", "to_bus", "circuit_id"]).any() or (branch[:, 5] <= 0).any():
        raise ValueError("The qualified AUX case has ambiguous circuit identities or normal ratings.")
    branches["loading_percent"] = 100 * np.maximum(np.hypot(*terms[:, :2].T), np.hypot(*terms[:, 2:].T)) / branch[:, 5]
    units = tables["Gen"]
    generators = pd.DataFrame({"bus_id": units.BusNum.astype(int), "unit_id": units.GenID,
                               "in_service": units.GenStatus.eq("Closed"), "source_p_mw": units.GenMWSetPoint.astype(float),
                               "source_q_mvar": units.GenMvrSetPoint.astype(float)})
    return {
        "case": "ACTIVSg2000, February 2018 PowerWorld AUX", "source_sha256": AUX_SHA256, "source_url": SOURCE_URL,
        "mode": "fixed_control_ac_replay", "engine": f"pandapower {pp.__version__} Newton–Raphson",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference_method": "Archived February 2018 AUX bus phasors; terminal powers reconstructed from circuit parameters",
        "regression_tolerances": {"bus_magnitude_pu": 1e-5, "bus_angle_deg": 1e-4, "terminal_mw": 0.002,
                                  "terminal_mvar": 0.03, "reactive_limit_mode_mvar": Q_LIMIT_TOL_MVAR},
        "summary": {"bus_count": len(bus), "branch_count": len(branch), "generator_count": len(units),
                    "online_generator_count": int(generators.in_service.sum()), "load_count": len(tables["Load"]),
                    "shunt_count": len(tables["Shunt"]), "generator_bus_count": len(ppc["gen"]),
                    "reactive_limited_generator_buses": limited, "base_mva": 100.0, "frequency_hz": 60.0,
                    "source_load_mw": float(bus[:, 2].sum()), "voltage_min_pu": float(vm.min()),
                    "voltage_max_pu": float(vm.max()), "max_voltage_difference_pu": vm_error,
                    "max_angle_difference_deg": va_error, "max_terminal_p_difference_mw": p_error,
                    "max_terminal_q_difference_mvar": q_error, "over_rate_a_count": int((branches.loading_percent > 100).sum())},
        "assumptions": ["Base case, fixed shunt positions and scheduled generator MW.",
                        "Online units at a common regulated bus share one voltage target and aggregate Q limits.",
                        "Generator buses at a recorded aggregate Q limit stay at recorded Q. Slack balances the island.",
                        "Source terminal flows reconstructed from archived AUX phasors and circuit parameters."],
        "buses": buses.to_dict("records"), "branches": branches.to_dict("records"),
        "generators": generators.to_dict("records"),
    }


def solve_public_pwb(path: Path | None = None) -> dict:
    """Replay the exact June 2016 native PWB with the reference bus identified by its published companion."""
    from collections import defaultdict, deque
    from io import StringIO
    import re

    import pandapower as pp
    from pandapower.converter import from_ppc
    from .powerworld_io import DEMO_PWB_SHA256, _read_powerworld
    from .pslf_case import DEMO_MATPOWER_SHA256

    report, network = _read_powerworld(path)
    if report["source_sha256"] != DEMO_PWB_SHA256:
        raise ValueError("Native PWB AC replay requires the exact June 2016 public PWB and its matched companion.")
    companion = DEMO_AUX.with_name("Texas2000_June2016.m.gz")
    reference = gzip.decompress(companion.read_bytes())
    if hashlib.sha256(reference).hexdigest() != DEMO_MATPOWER_SHA256:
        raise ValueError("The independent June 2016 MATPOWER solved-state reference has changed.")
    text = reference.decode("ascii").replace("\r", "")
    tables = {}
    for name in ("bus", "branch"):
        block = re.search(r"^mpc\." + name + r" = \[\n(.*?)^\];", text, re.M | re.S)
        if block is None:
            raise ValueError(f"Missing {name} table in the June 2016 companion.")
        tables[name] = np.loadtxt(StringIO(block[1]))
    case = network.to_ppc()
    bus, gen, branch = case["bus"], case["gen"], case["branch"]
    reference_bus = tables["bus"][tables["bus"][:, 1] == 3, 0]
    if reference_bus.tolist() != [1] or not np.array_equal(bus[:, 0], tables["bus"][:, 0]):
        raise ValueError("The PWB and its published independent reference disagree on bus identity.")
    bus[bus[:, 0] == reference_bus[0], 1] = 3
    limited = np.isclose(gen[:, 2], gen[:, 3], rtol=0, atol=Q_LIMIT_TOL_MVAR) | np.isclose(
        gen[:, 2], gen[:, 4], rtol=0, atol=Q_LIMIT_TOL_MVAR)
    bus[np.isin(bus[:, 0], gen[limited, 0]) & (bus[:, 1] != 3), 1] = 1
    net = from_ppc(case, f_hz=60)
    pp.runpp(net, algorithm="nr", init="dc", tolerance_mva=1e-8, max_iteration=50, numba=False,
             calculate_voltage_angles=True, enforce_q_lims=False, run_control=False)
    if not net.converged or not np.array_equal(net.bus.index, bus[:, 0]):
        raise ValueError("Incomplete or inconsistent June 2016 native PWB solve.")
    vm, va = net.res_bus[["vm_pu", "va_degree"]].to_numpy().T
    vm_error = float(np.abs(vm - bus[:, 7]).max())
    va_error = float(np.abs(va - bus[:, 8]).max())
    terms = source_terminal_flows(net, report["branches"])
    by_pair = defaultdict(deque)
    for i, row in enumerate(branch):
        by_pair[(int(row[0]), int(row[1]))].append(i)
    matched = []
    for row in tables["branch"]:
        indices = by_pair[(int(row[0]), int(row[1]))]
        if not indices:
            raise ValueError("The PWB and its published terminal-flow table disagree on circuit identity.")
        matched.append(indices.popleft())
    if any(by_pair.values()) or not np.allclose(branch[matched, 2:5], tables["branch"][:, 2:5], rtol=0, atol=1e-5):
        raise ValueError("Parallel circuit inventory or impedance differs from the PWB reference.")
    delta = np.abs(terms[matched] - tables["branch"][:, 13:17])
    p_error = float(delta[:, (0, 2)].max())
    q_error = float(delta[:, (1, 3)].max())
    if not np.isfinite([p_error, q_error, vm_error, va_error]).all() or (
            vm_error > 1e-5 or va_error > 1e-4 or max(p_error, q_error) > 0.01):
        raise ValueError("The PWB AC replay exceeds its voltage, angle or 0.01 MW/Mvar terminal-flow envelope.")
    name_block = re.search(r"^mpc\.bus_name = \{\n(.*?)^\};", text, re.M | re.S)
    if name_block is None:
        raise ValueError("The PWB companion's bus names are missing.")
    names = [n.replace("''", "'") for n in re.findall(r"^\s*'(.*)';\s*$", name_block[1], re.M)]
    for row, v, a, name in zip(report["buses"], vm, va, names, strict=True):
        row.update(voltage_pu=float(v), angle_deg=float(a), companion_name=name)
    for row, (pf, qf, pt, qt) in zip(report["branches"], terms, strict=True):
        row.update(p_from_mw=float(pf), q_from_mvar=float(qf), p_to_mw=float(pt), q_to_mvar=float(qt),
                   loading_percent=float(100 * max(np.hypot(pf, qf), np.hypot(pt, qt)) / row["rating_a_mva"]))
    report.update(mode="fixed_control_ac_replay", engine=f"PowerIO 0.12.5 and pandapower {pp.__version__} Newton–Raphson",
                  reference_method="June 2016 published MATPOWER terminal flows", reference_bus_id=1,
                  reference_sha256=DEMO_MATPOWER_SHA256, reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  regression_tolerances={"bus_magnitude_pu": 1e-5, "bus_angle_deg": 1e-4, "terminal_mw": 0.01,
                                         "terminal_mvar": 0.01, "reactive_limit_mode_mvar": Q_LIMIT_TOL_MVAR})
    report["diagnostics"].append({"code": "MATCHED_COMPANION_REFERENCE_BUS", "severity": "info",
                                  "message": "The replay reconciled the missing PWB reference type using "
                                             "bus 1 from the fingerprinted June 2016 MATPOWER companion."})
    report["assumptions"].extend(["The same-release MATPOWER export supplies the slack bus identity and companion bus names.",
                                  "Recorded shunts and reactive-limit modes are held fixed. The solve uses binary PWB "
                                  "electrical parameters, native generator setpoints and a DC starting point."])
    report["summary"].update(voltage_min_pu=float(vm.min()), voltage_max_pu=float(vm.max()),
                             max_voltage_difference_pu=vm_error, max_angle_difference_deg=va_error,
                             max_terminal_p_difference_mw=p_error, max_terminal_q_difference_mvar=q_error,
                             reactive_limited_generator_buses=int(limited.sum()), reference_bus_id=1,
                             over_rate_a_count=sum(b["loading_percent"] > 100 for b in report["branches"]))
    return report


def main() -> None:
    """Run the read-only inventory, public fixed-control replay or Windows SimAuto export."""
    from .powerworld_io import export_pwb_raw, inspect_powerworld
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="Independently solve the bundled or specified qualified public AUX.")
    replay.add_argument("source", nargs="?", type=Path)
    pwb = commands.add_parser("replay-pwb", help="Independently solve the exact June 2016 PWB with its reference.")
    pwb.add_argument("source", nargs="?", type=Path)
    inventory = commands.add_parser("inventory", help="Inspect a recognized PWB or AUX locally using PowerIO.")
    inventory.add_argument("source", type=Path)
    export = commands.add_parser("export-raw", help="Export PWB to a new PTI33 RAW in licensed Windows SimAuto.")
    export.add_argument("source", type=Path)
    for cmd in (replay, pwb, inventory, export):
        cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "export-raw":
        export_pwb_raw(args.source, args.output)
        return
    actions = {"replay": solve_powerworld_aux, "replay-pwb": solve_public_pwb, "inventory": inspect_powerworld}
    report = actions[args.command](args.source)
    with new_output(args.output) as target:
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], allow_nan=False))


if __name__ == "__main__":
    main()
