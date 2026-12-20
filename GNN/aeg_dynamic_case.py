"""Run a positive-sequence disturbance on a checked PTI RAW and matching DYR pair."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

from .aeg_dynamic_event import END_S, FAULT_START_S, DynamicFault
from .raw_interchange import _check_subset, _source_records

INTERACTIVE_BUS_LIMIT = 150
STEP_S = 1 / 120
# Research envelope for the WECC replica ladder, independent of the interactive worker.
OFFLINE_BUS_LIMIT = 2137
OFFLINE_MACHINE_LIMIT = 348
OFFLINE_CIRCUIT_LIMIT = 3156
OFFLINE_LOAD_LIMIT = 1248
OFFLINE_SHUNT_LIMIT = 480
OFFLINE_TRACE_VALUES = 1_000_000
MODEL_CLASSES = {"GENROU": "machine", "GENCLS": "machine", "TGOV1": "governor", "EXDC2": "exciter"}
_LOAD_FRACTIONS = dict(p2p=0., p2i=0., p2z=1., q2q=0., q2i=0., q2z=1.)


def validate_dyr(data: bytes, generators: set[tuple[int, str]]) -> Counter:
    """Require complete numeric records, exact machine keys and one model per device role."""
    text = data.decode("utf-8-sig").strip()
    if not text.endswith("/"):
        raise ValueError("DYR must end each model record with a slash.")
    found, machines, counts = set(), set(), Counter()
    for record in text[:-1].split("/"):
        if re.match(r"""\s*\w+[,\s]+['"]Toggle['"][,\s]+""", record, re.I):
            raise ValueError("The DYR contains an embedded Toggle event. This study applies its own bus fault. "
                             "Use a verified fault-only dynamics input or run the original event sequence in ANDES.")
        match = re.fullmatch(r"\s*(\d+)[,\s]+\s*'([^']+)'[,\s]+([A-Za-z0-9]+)[,\s]+(.+?)\s*", record, re.S)
        if not match:
            raise ValueError("Expected an unambiguous numeric DYR record with one model per slash.")
        bus, model, ident = int(match[1]), match[2].strip(), match[3]
        if model not in MODEL_CLASSES:
            raise ValueError(f"Unsupported DYR model {model}. Supported models: " + ", ".join(MODEL_CLASSES))
        values = [float(v) for v in re.split(r"[,\s]+", match[4].strip())]
        if len(values) != {"GENCLS": 2, "GENROU": 14, "EXDC2": 16, "TGOV1": 7}[model]:
            raise ValueError(f"Incorrect parameter count for {model} at bus {bus}.")
        if not all(map(math.isfinite, values)):
            raise ValueError("DYR contains nonfinite parameters.")
        if model == "EXDC2" and values[11] != 0:
            raise ValueError("ANDES 2.0.0 EXDC2 conversion supports only the qualified zero Switch value.")
        key = (bus, ident)
        role = (*key, MODEL_CLASSES[model])
        if key not in generators or role in found:
            raise ValueError("Duplicate model role or machine identifier does not match a RAW generator.")
        if role[2] == "machine":
            machines.add(key)
        found.add(role)
        counts[model] += 1
    if not generators or machines != generators:
        raise ValueError("Every online RAW generator needs one matching DYR machine model.")
    return counts


def _check_dynamic_raw(tables: dict) -> None:
    """Reject additional electrical inputs the ANDES RAW conversion leaves out."""
    _check_subset(tables)
    for load in tables["load"]:
        if any(float(v or 0) != 0 for v in load[14:16]):
            raise ValueError("Embedded load-row distributed generation requires a separate dynamic model.")
    for gen in tables["generator"]:
        if tuple(float(v) for v in gen[11:14]) != (0., 0., 1.):
            raise ValueError("Model the generator step-up transformer explicitly; RT/XT must be zero and GTAP one.")


def check_interactive_size(bus_count: int) -> None:
    """Apply the same admission rule to the web form and default worker."""
    if bus_count > INTERACTIVE_BUS_LIMIT:
        raise ValueError(f"The interactive ANDES adapter accepts up to {INTERACTIVE_BUS_LIMIT} source buses.")


def _offline_budget(tables: dict, counts: Counter, stop_s: float, include_states: bool) -> dict[str, int]:
    """Bound equipment and selected trace storage before importing the numerical stack."""
    buses, machines = len(tables["bus"]), len(tables["generator"])
    circuits = len(tables["branch"]) + len(tables["transformer"]) // 4
    loads, shunts = len(tables["load"]), len(tables["fixed shunt"])
    if set(counts) != {"GENCLS"}:
        raise ValueError("Experimental offline TDS supports GENCLS only, without controls.")
    if (buses > OFFLINE_BUS_LIMIT or machines > OFFLINE_MACHINE_LIMIT or circuits > OFFLINE_CIRCUIT_LIMIT
            or loads > OFFLINE_LOAD_LIMIT or shunts > OFFLINE_SHUNT_LIMIT):
        raise ValueError(f"Offline TDS accepts up to {OFFLINE_BUS_LIMIT} buses, {OFFLINE_MACHINE_LIMIT} "
                         f"machines, {OFFLINE_CIRCUIT_LIMIT} circuits including transformers, "
                         f"{OFFLINE_LOAD_LIMIT} loads and {OFFLINE_SHUNT_LIMIT} fixed shunts.")
    channels = 1 + buses + (buses + 2 * machines if include_states else 0)
    # Initial point plus allowance for the two switching instants and adjacent samples.
    rows = math.ceil(stop_s / STEP_S) + 10
    if channels * rows > OFFLINE_TRACE_VALUES:
        raise ValueError(f"Offline TDS exceeds {OFFLINE_TRACE_VALUES} trace values. Shorten the study "
                         "or omit --include-states. The solver step will not be coarsened.")
    return dict(buses=buses, machines=machines, circuits=circuits, loads=loads, fixed_shunts=shunts, columns=channels,
                estimated_rows=rows, max_rows=OFFLINE_TRACE_VALUES // channels)


def run_pair(raw: Path, dyr: Path, fault_bus: int, duration_s: float, pycode: Path | None, *, include_states: bool = False,
             start_s: float = FAULT_START_S, stop_s: float = END_S, rf_pu: float = 0., xf_pu: float = 1e-4,
             offline_tds: bool = False) -> tuple[dict, pd.DataFrame]:
    """Run the checked pair, with intact modes unless explicitly requesting offline TDS."""
    if offline_tds and any(not 0 < path.stat().st_size <= 8 * 1024**2 for path in (raw, dyr)):
        raise ValueError("Offline TDS requires nonempty RAW and DYR files up to 8 MiB each.")
    raw_data, dyr_data = raw.read_bytes(), dyr.read_bytes()
    info, tables = _source_records(raw_data)
    _check_dynamic_raw(tables)
    ids = [int(r[0]) for r in tables["bus"]]
    event = DynamicFault(fault_bus, start_s, start_s + duration_s, stop_s, rf_pu, xf_pu)
    event.validate(set(ids))
    if not offline_tds:
        check_interactive_size(len(ids))
    counts = validate_dyr(dyr_data, {(int(r[0]), r[1].strip()) for r in tables["generator"]})
    budget = _offline_budget(tables, counts, stop_s, include_states) if offline_tds else None

    import andes
    import numpy as np
    import pandas as pd
    from .dynamic_benchmark import count_poles, extra_channels, initial_ac, modal_damping, trace_columns, voltage_recovery
    if andes.__version__ != "2.0.0":
        raise ValueError("The dynamic file adapter requires ANDES 2.0.0.")
    # Match raw_interchange's cached equations. Repeating the 2.0.0 ZIP defaults
    # here reorders config keys and can trigger multiprocessing code generation.
    # The effective fractions are checked explicitly before accepting the solve.
    options = dict(no_output=True, default_config=True, config_option=["PQ.pq2z=0", "PV.pv2pq=1"])
    if pycode:
        options["pycode_path"] = str(pycode)
    # Load the exact bytes validated and hashed, even when invoked directly on local files.
    with TemporaryDirectory(prefix="aeg-pair-") as scratch:
        staged_raw, staged_dyr = Path(scratch) / "input.raw", Path(scratch) / "input.dyr"
        staged_raw.write_bytes(raw_data)
        staged_dyr.write_bytes(dyr_data)
        system = andes.load(str(staged_raw), addfile=str(staged_dyr), setup=False, **options)
    if (system is None or list(system.Bus.idx.v) != ids
            or any(system.models[name].n != count for name, count in counts.items())
            or system.PV.n + system.Slack.n != len(tables["generator"])
            or system.Shunt.n != len(tables["fixed shunt"]) or system.PQ.n != len(tables["load"])):
        raise ValueError("ANDES imported an unexpected source equipment or dynamic model inventory.")
    if not np.isclose(float(system.config.mva), info["base_mva"], rtol=1e-12, atol=0.):
        raise ValueError("The ANDES system MVA base differs from the RAW base used for fault impedance.")
    expected = [(int(r[0]), int(r[1]), int(r[13])) for r in tables["branch"]]
    expected += [(int(r[0]), int(r[1]), int(r[11])) for r in tables["transformer"][::4]]
    if list(zip(system.Line.bus1.v, system.Line.bus2.v, system.Line.u.v, strict=True)) != expected:
        raise ValueError("Imported circuit terminals or service state changed.")
    machines = [system.models[m] for m in counts if MODEL_CLASSES[m] == "machine"]
    for model in machines:
        model.fn.v[:] = [info["frequency_hz"]] * model.n
    clear = event.clear_s
    system.add("Fault", bus=fault_bus, tf=start_s, tc=clear, rf=rf_pu, xf=xf_pu)
    system.TDS.config.tf = stop_s
    system.TDS.config.tstep = STEP_S
    system.TDS.config.tol = 1e-6
    system.TDS.config.test_init = 1
    system.TDS.config.no_tqdm = 1
    if budget is not None:
        system.add("Output", model="Bus", varname="v")
        if include_states:
            system.add("Output", model="Bus", varname="a")
            system.add("Output", model="GENCLS", varname="delta")
            system.add("Output", model="GENCLS", varname="omega")
        # With no_output, ANDES clears history at max_store. Reject any such suffix below.
        system.TDS.config.limit_store = 1
        system.TDS.config.max_store = budget["max_rows"] + 1
    if not system.setup() or not system.PFlow.run() or not system.PFlow.converged:
        raise RuntimeError("Dynamic-case setup or initial AC solve failed.")
    if any(not np.all(np.asarray(m.fn.v) == info["frequency_hz"]) for m in machines):
        raise RuntimeError("Dynamic machine frequencies differ from the RAW base frequency.")
    fractions = {k: float(getattr(system.PQ.config, k)) for k in _LOAD_FRACTIONS}
    if fractions != _LOAD_FRACTIONS:
        raise RuntimeError("The dynamic load conversion differs from the configured ZIP fractions.")
    source_limits = {int(r[0]): (r[1].strip(), float(r[17]), float(r[16]), float(r[5]), float(r[4]))
                     for r in tables["generator"]}
    starting = initial_ac(system, source_limits)
    source_vm = np.array([float(r[7]) for r in tables["bus"]])
    if not np.isfinite(source_vm).all():
        raise ValueError("A source bus has nonfinite starting voltage.")
    starting["max_abs_delta_from_raw_vm_pu"] = float(np.max(np.abs(system.Bus.v.v - source_vm)))
    if budget is None:
        # EIG initializes the dynamic states at the intact starting operating point.
        if not system.EIG.run() or system.exit_code or not system.TDS.test_ok:
            raise RuntimeError("Initial-equilibrium eigenanalysis failed.")
        modal = dict(modes=modal_damping(system.EIG.mu), eigenvalue_real_tolerance_per_s=system.EIG.config.tol,
                     eigenvalue_counts=count_poles(system.EIG.mu, system.EIG.config.tol))
    else:
        system.TDS.init()
        if system.exit_code or not system.TDS.initialized or not system.TDS.test_ok:
            raise RuntimeError("Offline TDS failed the initial-equilibrium residual check.")
        if 1 + len(system.Output.yidx) + len(system.Output.xidx) != budget["columns"]:
            raise RuntimeError("ANDES selected an unexpected number of offline channels.")
        # Following explicit init(), run() resumes at t=h. Save the verified t=0
        # equilibrium as a sentinel so a reset of ANDES history is detectable.
        system.dae.store()
        modal = dict(modes=None, eigenvalue_real_tolerance_per_s=None, eigenvalue_counts=None,
                     offline_tds_budget=budget)
    if not system.TDS.run() or system.exit_code or system.TDS.busted or not system.TDS.initialized:
        raise RuntimeError("The dynamic trajectory failed to initialize or converge.")
    t = np.asarray(system.dae.ts.t)
    if t.ndim != 1 or len(t) < 2 or (budget is not None and (t[0] != 0 or len(t) > budget["max_rows"])):
        raise RuntimeError("Incomplete trajectory or trace storage limit exceeded. Shorten the study.")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or not np.any((t > start_s) & (t < clear)):
        raise RuntimeError("Expected ordered, finite samples covering the fault interval.")
    if budget is not None and any(not np.isclose(t, s, atol=1e-10, rtol=0).any() for s in (start_s, clear)):
        raise RuntimeError("The offline trajectory is missing a fault switching instant.")
    if not np.isclose(t[-1], stop_s, atol=1e-8, rtol=0):
        raise RuntimeError(f"The time-domain study ended before {stop_s:g} seconds.")
    vm = np.asarray(system.dae.ts.y[:, trace_columns(system, system.Bus.v)])
    if vm.shape != (len(t), len(ids)) or not np.isfinite(vm).all() or np.any(vm < 0):
        raise RuntimeError("Invalid bus voltage magnitudes in the dynamic trajectory.")
    window_complete = t[-1] >= clear + 10
    recovery = voltage_recovery(t, vm, list(map(str, ids)), system.Bus.Vn.v, clear) if window_complete else []
    frame = pd.DataFrame(vm, columns=[f"bus_{b}_vm_pu" for b in ids])
    frame.insert(0, "time_s", t)
    report = {"case": "Uploaded RAW and DYR pair", "case_sha256": hashlib.sha256(raw_data).hexdigest(),
              "dyr_sha256": hashlib.sha256(dyr_data).hexdigest(), "source_settings": info,
              "study_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "versions": {s: version(s) for s in ("andes", "numpy", "pandas", "scipy")},
              "dynamic_models": dict(counts), "executed_at_utc": datetime.now(timezone.utc).isoformat(),
              "initial_ac": starting, "dynamic_load_fraction": fractions,
              "machine_frequency_hz": info["frequency_hz"],
              "event": {"bus": fault_bus, "type": "temporary balanced three-phase ground fault",
                        "applied_s": start_s, "cleared_s": clear, "rf_pu": rf_pu, "xf_pu": xf_pu,
                        "post_clear_network": "original intact network"},
              "simulation": {"method": system.TDS.config.method, "requested_step_s": STEP_S,
                             "run_horizon_s": stop_s, "number_of_samples": len(frame), "converged": True,
                             "nonlinear_tolerance": 1e-6, "initial_residual_check_passed": bool(system.TDS.test_ok),
                             "actual_max_sample_interval_s": float(np.diff(t).max()), "options": options["config_option"]},
              "voltage_scope": "0.90 pu recovery at source buses above 100 kV", "recovery": recovery,
              "recovery_window_complete": bool(window_complete),
              "modal_analysis": "not run (offline TDS only)" if offline_tds else "intact equilibrium", **modal}
    if include_states:
        frame, report["state_channels"] = extra_channels(system, frame)
        report["state_export_sha256"] = hashlib.sha256(Path(__file__).with_name("dynamic_benchmark.py").read_bytes()).hexdigest()
    return report, frame


def main() -> None:
    """Run inside the GUI's isolated temporary directory."""
    args = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "dyr", "trace", "report"):
        args.add_argument("--" + key, required=True, type=Path)
    args.add_argument("--bus", required=True, type=int)
    args.add_argument("--duration", required=True, type=float)
    args.add_argument("--start", type=float, default=FAULT_START_S)
    args.add_argument("--stop", type=float, default=END_S)
    args.add_argument("--rf", type=float, default=0.)
    args.add_argument("--xf", type=float, default=1e-4)
    args.add_argument("--include-states", action="store_true", help="Add bus angles and machine states to the CSV")
    args.add_argument("--offline-tds", action="store_true",
                      help="Experimental bounded GENCLS time-domain study without eigenanalysis")
    args.add_argument("--pycode-dir", type=Path)
    parsed = args.parse_args()
    from .output_files import new_output
    if len({p.resolve() for p in (parsed.raw, parsed.dyr, parsed.trace, parsed.report)}) != 4:
        raise ValueError("Inputs and outputs must have distinct paths.")
    report, trace = run_pair(parsed.raw, parsed.dyr, parsed.bus, parsed.duration, parsed.pycode_dir,
                             include_states=parsed.include_states, offline_tds=parsed.offline_tds,
                             start_s=parsed.start, stop_s=parsed.stop, rf_pu=parsed.rf, xf_pu=parsed.xf)
    with new_output(parsed.trace) as temp:
        trace.to_csv(temp, index=False)
        with temp.open("rb") as stream:
            report["trace_csv_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with new_output(parsed.report) as temp:
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
