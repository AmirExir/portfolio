"""Run a positive-sequence disturbance on a checked PTI RAW and matching DYR pair."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .aeg_dynamic_event import DynamicFault
from .dynamic_benchmark import END_S, FAULT_START_S, count_poles, extra_channels, initial_ac, modal_damping, voltage_recovery
from .raw_interchange import _check_subset, _source_records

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
        if not np.isfinite(values).all():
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


def run_pair(raw: Path, dyr: Path, fault_bus: int, duration_s: float, pycode: Path | None, *, include_states: bool = False,
             start_s: float = FAULT_START_S, stop_s: float = END_S, rf_pu: float = 0., xf_pu: float = 1e-4) -> tuple[dict, pd.DataFrame]:
    """Return fault voltage trajectories and independent intact-equilibrium oscillatory modes."""
    import andes
    if andes.__version__ != "2.0.0":
        raise ValueError("The dynamic file adapter requires ANDES 2.0.0.")
    raw_data, dyr_data = raw.read_bytes(), dyr.read_bytes()
    info, tables = _source_records(raw_data)
    _check_dynamic_raw(tables)
    ids = [int(r[0]) for r in tables["bus"]]
    event = DynamicFault(fault_bus, start_s, start_s + duration_s, stop_s, rf_pu, xf_pu)
    event.validate(set(ids))
    if len(ids) > 150:
        raise ValueError("The interactive ANDES adapter accepts up to 150 source buses.")
    counts = validate_dyr(dyr_data, {(int(r[0]), r[1].strip()) for r in tables["generator"]})
    options = dict(no_output=True, default_config=True, config_option=[
        "PQ.pq2z=0", "PV.pv2pq=1", *(f"PQ.{k}={v}" for k, v in _LOAD_FRACTIONS.items())])
    if pycode:
        options["pycode_path"] = str(pycode)
    system = andes.load(str(raw), addfile=str(dyr), setup=False, **options)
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
    system.TDS.config.tstep = 1/120
    system.TDS.config.tol = 1e-6
    system.TDS.config.test_init = 1
    system.TDS.config.no_tqdm = 1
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
    # EIG initializes the dynamic states at the intact starting operating point.
    if not system.EIG.run() or system.exit_code or not system.TDS.test_ok:
        raise RuntimeError("Initial-equilibrium eigenanalysis failed.")
    modes = modal_damping(system.EIG.mu)
    eigen_counts = count_poles(system.EIG.mu, system.EIG.config.tol)
    if not system.TDS.run() or system.exit_code or system.TDS.busted or not system.TDS.initialized:
        raise RuntimeError("The dynamic trajectory failed to initialize or converge.")
    t = np.asarray(system.dae.ts.t)
    if not np.isclose(t[-1], stop_s, atol=1e-8, rtol=0):
        raise RuntimeError(f"The time-domain study ended before {stop_s:g} seconds.")
    vm = np.asarray(system.dae.ts.y[:, system.Bus.v.a])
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
              "simulation": {"method": system.TDS.config.method, "requested_step_s": 1/120,
                             "run_horizon_s": stop_s, "number_of_samples": len(frame), "converged": True,
                             "nonlinear_tolerance": 1e-6, "initial_residual_check_passed": bool(system.TDS.test_ok),
                             "actual_max_sample_interval_s": float(np.diff(t).max()), "options": options["config_option"]},
              "voltage_scope": "0.90 pu recovery at source buses above 100 kV", "recovery": recovery,
              "recovery_window_complete": bool(window_complete),
              "modes": modes, "eigenvalue_real_tolerance_per_s": system.EIG.config.tol, "eigenvalue_counts": eigen_counts}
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
    args.add_argument("--pycode-dir", type=Path)
    parsed = args.parse_args()
    from .output_files import new_output
    report, trace = run_pair(parsed.raw, parsed.dyr, parsed.bus, parsed.duration, parsed.pycode_dir, include_states=parsed.include_states,
                             start_s=parsed.start, stop_s=parsed.stop, rf_pu=parsed.rf, xf_pu=parsed.xf)
    if len({p.resolve() for p in (parsed.raw, parsed.dyr, parsed.trace, parsed.report)}) != 4:
        raise ValueError("Inputs and outputs must have distinct paths.")
    with new_output(parsed.trace) as temp:
        trace.to_csv(temp, index=False)
        report["trace_csv_sha256"] = hashlib.sha256(temp.read_bytes()).hexdigest()
    with new_output(parsed.report) as temp:
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
