"""Evaluate an academic positive-sequence transient and its intact equilibrium."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .aeg_dynamic_event import END_S, FAULT_START_S
from .output_files import new_output

CASE = "kundur/kundur_full.xlsx"
FAULT_CLEAR_S = 1.1
SOURCE = "https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=47"


def voltage_recovery(time_s: np.ndarray, vm_pu: np.ndarray, bus_ids: list[str], nominal_kv: np.ndarray,
                     clearing_s: float) -> list[dict[str, Any]]:
    """Summarize first and final observed returns to 0.90 pu at buses above 100 kV.

    The final return is measured through the end of the supplied finite trace.
    Only times strictly after clearing are used because a switching instant can
    contain the left-limit voltage. Windows include their deadline.
    """
    t = np.asarray(time_s, dtype=float)
    voltages = np.asarray(vm_pu, dtype=float)
    kv = np.asarray(nominal_kv, dtype=float)
    if (t.ndim != 1 or t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not np.isfinite(clearing_s) or not t[0] < clearing_s or t[-1] < clearing_s + 10):
        raise ValueError("Recovery requires an ordered trace spanning pre-clearing through ten seconds after clearing.")
    if (voltages.shape != (len(t), len(bus_ids)) or kv.shape != (len(bus_ids),)
            or len(set(bus_ids)) != len(bus_ids) or not np.isfinite(voltages).all() or (voltages < 0).any()
            or not np.isfinite(kv).all() or (kv <= 0).any()):
        raise ValueError("Finite voltage magnitudes and nominal kV must align with unique bus IDs and time.")
    post = t > clearing_s
    delay = t[post] - clearing_s
    results = []
    for index in np.flatnonzero(kv > 100.0):
        curve = voltages[post, index]
        above = np.flatnonzero(curve >= 0.90)
        below = np.flatnonzero(curve < 0.90)
        first = float(delay[above[0]]) if above.size else None
        final_index = int(below[-1]) + 1 if below.size else 0
        sustained = float(delay[final_index]) if final_index < len(curve) else None
        results.append({
            "bus": str(bus_ids[index]), "nominal_kv": float(kv[index]),
            "min_post_clear_pu": float(curve.min()), "first_return_after_clear_s": first,
            "stays_above_through_trace_after_clear_s": sustained,
            "first_by_5s": first is not None and first <= 5.0 + 1e-9,
            "first_by_10s": first is not None and first <= 10.0 + 1e-9,
        })
    return results


def modal_damping(eigenvalues: np.ndarray) -> list[dict[str, float | bool]]:
    """Summarize one member of each conjugate pair within the 0.2–2 Hz damped band."""
    values = np.asarray(eigenvalues, dtype=complex)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Modal analysis requires finite eigenvalues.")
    results = []
    for pole in values:
        hz = float(pole.imag / (2 * np.pi))
        if 0.2 <= hz <= 2.0:
            damping = float(-pole.real / np.abs(pole))
            results.append({"real_per_s": float(pole.real), "imag_rad_per_s": float(pole.imag),
                            "damped_hz": hz, "damping_percent": 100 * damping,
                            "at_least_3_percent": damping >= 0.03})
    return sorted(results, key=lambda row: row["damped_hz"])


def count_poles(eigenvalues: np.ndarray, tolerance: float) -> dict[str, int]:
    """Partition all finite poles by the real part using one symmetric zero tolerance."""
    poles = np.asarray(eigenvalues, dtype=complex)
    if (poles.ndim != 1 or not poles.size or not np.isfinite(poles).all()
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Provide finite eigenvalues and a nonnegative real-part tolerance.")
    real = poles.real
    return {"positive_real": int(np.sum(real > tolerance)),
            "zero_real": int(np.sum(np.abs(real) <= tolerance)),
            "negative_real": int(np.sum(real < -tolerance))}


def initial_ac(system: Any, source_limits: dict[int, tuple] | None = None) -> dict:
    """Capture solved swing MW/Mvar and voltage phasors before dynamic initialization."""
    base = system.config.mva
    slack = system.Slack
    swing = []
    for i, bus in enumerate(slack.bus.v):
        p, q = float(slack.p.v[i] * base), float(slack.q.v[i] * base)
        if source_limits is None:
            device = str(slack.idx.v[i])
            pmin, pmax, qmin, qmax = (float(getattr(slack, col).v[i] * base)
                                      for col in ("pmin", "pmax", "qmin", "qmax"))
        else:
            device, pmin, pmax, qmin, qmax = source_limits[int(bus)]
        if not np.isfinite([p, q, pmin, pmax, qmin, qmax]).all() or pmin > pmax or qmin > qmax:
            raise ValueError("The starting swing injection or its declared limits are invalid.")
        swing.append(dict(bus_id=int(bus), device_id=device, p_mw=p, q_mvar=q,
                          min_p_mw=pmin, max_p_mw=pmax, min_q_mvar=qmin, max_q_mvar=qmax,
                          within_declared_bounds=pmin-1e-6 <= p <= pmax+1e-6 and qmin-1e-6 <= q <= qmax+1e-6))
    vm, va = np.asarray(system.Bus.v.v), np.rad2deg(system.Bus.a.v)
    if not np.isfinite([vm, va]).all() or np.any(vm <= 0):
        raise ValueError("The pre-event AC solution contains an invalid bus voltage.")
    return dict(swing=swing, buses=[dict(bus_id=int(bus), vm_pu=float(v), angle_degree=float(a))
                                    for bus, v, a in zip(system.Bus.idx.v, vm, va, strict=True)])


def trace_columns(system: Any, variable: Any) -> np.ndarray:
    """Map DAE addresses to recorded columns in device order, including ANDES Output subsets."""
    addresses = np.asarray(variable.a, dtype=int)
    if not system.Output.n:
        return addresses
    stored = np.asarray(system.Output.xidx if variable.v_code == "x" else system.Output.yidx)
    columns = np.searchsorted(stored, addresses)
    if np.any(columns >= stored.size) or not np.array_equal(stored[columns], addresses):
        raise RuntimeError("ANDES did not record every requested dynamic channel.")
    return columns


def extra_channels(system: Any, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Read recorded algebraic bus angles and synchronous-machine states on the same time grid."""
    arrays, records = {}, {}
    bus_angles = system.dae.ts.y[:, trace_columns(system, system.Bus.a)]
    for i, bus in enumerate(system.Bus.idx.v):
        key = f"bus_{bus}_va_deg"
        arrays[key] = np.rad2deg(bus_angles[:, i])
        records[key] = dict(quantity="Bus angle", label=f"Bus {bus}", unit="°", source_bus=str(bus))
    for name in ("GENCLS", "GENROU"):
        machine = getattr(system, name)
        if not machine.n:
            continue
        delta = trace_columns(system, machine.delta)
        omega = trace_columns(system, machine.omega)
        for i, (idx, bus) in enumerate(zip(machine.idx.v, machine.bus.v, strict=True)):
            key = f"{name}_{idx}_delta_deg"
            label = f"{name} {idx} · bus {bus}"
            arrays[key] = np.rad2deg(system.dae.ts.x[:, delta[i]])
            records[key] = dict(quantity="Rotor angle", label=label, unit="°", source_bus=str(bus))
            key = f"{name}_{idx}_omega_pu"
            arrays[key] = system.dae.ts.x[:, omega[i]]
            records[key] = dict(quantity="Rotor speed", label=label, unit="pu", source_bus=str(bus))
    if any(np.shape(v) != (len(frame),) or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("The dynamic state channels are incomplete or nonfinite.")
    return pd.concat([frame, pd.DataFrame(arrays, index=frame.index)], axis=1), records


def run_kundur(step_s: float = 1 / 120, pycode_dir: Path | None = None, *, include_states: bool = False) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run the public ANDES tutorial disturbance and an independent initial-equilibrium EIG."""
    if not np.isfinite(step_s) or not 0 < step_s <= 1 / 30:
        raise ValueError("Specify a positive requested step up to 1/30 second.")
    try:
        import andes
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install GNN/requirements-dynamics.txt in a separate environment.") from exc
    case = Path(andes.get_case(CASE))
    options = {"no_output": True, "default_config": True}
    if pycode_dir:
        options["pycode_path"] = str(pycode_dir)
    ss = andes.load(str(case), setup=False, **options)
    if ss is None or ss.Toggle.idx.v != [1] or ss.Fault.n or ss.Alter.n:
        raise ValueError("Unexpected event inventory in the bundled Kundur case.")
    # The source case includes a separate line trip. The documented fault trial disables it.
    ss.Toggle.set("u", 1, 0)
    ss.add("Fault", bus=5, tf=FAULT_START_S, tc=FAULT_CLEAR_S, rf=0.0, xf=1e-4)
    if not ss.setup() or not ss.PFlow.run() or not ss.PFlow.converged:
        raise RuntimeError("The public case failed setup or power-flow initialization.")
    starting = initial_ac(ss)
    ss.TDS.config.tf = END_S
    ss.TDS.config.tstep = step_s
    ss.TDS.config.tol = 1e-6
    ss.TDS.config.no_tqdm = 1
    if not ss.TDS.run() or ss.exit_code or not ss.TDS.initialized or ss.TDS.busted or not ss.TDS.test_ok:
        raise RuntimeError(f"The time-domain study failed: {ss.TDS.err_msg}")
    t = np.asarray(ss.dae.ts.t)
    volts = ss.dae.ts.y[:, ss.Bus.v.a]
    ids = [str(item) for item in ss.Bus.idx.v]
    if not np.isclose(t[-1], END_S, rtol=0.0, atol=1e-8):
        raise RuntimeError("The solver stopped before the specified study horizon.")
    rows = voltage_recovery(t, volts, ids, ss.Bus.Vn.v, FAULT_CLEAR_S)
    eig = andes.load(str(case), **options)
    if (eig is None or not eig.PFlow.run() or not eig.PFlow.converged or not eig.EIG.run()
            or eig.exit_code or not eig.TDS.test_ok):
        raise RuntimeError("Initial-equilibrium eigenanalysis failed.")
    summary = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(), "case": CASE,
        "case_sha256": hashlib.sha256(case.read_bytes()).hexdigest(),
        "study_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("andes", "numpy", "scipy", "pandas", "kvxopt")},
        "inventory": {name: model.n for name, model in ss.models.items() if model.n},
        "event": {"bus": "5", "type": "ANDES tutorial temporary balanced three-phase ground fault",
                  "applied_s": FAULT_START_S, "cleared_s": FAULT_CLEAR_S, "rf_pu": 0, "xf_pu": 1e-4,
                  "source_toggle_disabled": True, "post_clear_network": "original intact network",
                  "nerc_category": "unclassified academic disturbance"},
        "simulation": {"method": ss.TDS.config.method, "requested_step_s": step_s,
                       "nonlinear_tolerance": ss.TDS.config.tol, "run_horizon_s": END_S,
                       "number_of_samples": len(t), "actual_max_sample_interval_s": float(np.diff(t).max()),
                       "converged": True},
        "criteria_reference": {"source": SOURCE, "compiled_guide_date": "2026-12-01",
                               "section_revision_date": "2026-10-29", "page": "4-7",
                               "voltage": "4.1.1.5(1)(a)-(b)", "damping": "4.1.1.6(1)"},
        "initial_ac": starting, "machine_frequency_hz": float(ss.GENROU.fn.v[0]),
        "dynamic_load_fraction": {key: float(getattr(ss.PQ.config, key))
                                  for key in ("p2p", "p2i", "p2z", "q2q", "q2i", "q2z")},
        "threshold_pu": 0.90, "voltage_scope": "transmission-level buses above 100 kV",
        "eligible_buses": len(rows), "all_buses": len(ids), "recovery": rows,
        "modal_scope": "all intact pre-event equilibrium modes with damped frequency from 0.2 through 2 Hz",
        "modes": modal_damping(eig.EIG.mu),
        "eigenvalue_real_tolerance_per_s": eig.EIG.config.tol,
        "eigenvalue_counts": count_poles(eig.EIG.mu, eig.EIG.config.tol),
    }
    frame = pd.DataFrame(volts, columns=[f"bus_{name}_vm_pu" for name in ids])
    frame.insert(0, "time_s", t)
    if include_states:
        frame, summary["state_channels"] = extra_channels(ss, frame)
    return summary, frame


def main() -> None:
    """Write the deterministic benchmark results and optional voltage time series."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Optional new CSV for all bus voltage time series")
    parser.add_argument("--step-s", type=float, default=1 / 120)
    parser.add_argument("--include-states", action="store_true", help="Export bus angles, rotor angles and rotor speeds alongside bus magnitudes")
    parser.add_argument("--pycode-dir", type=Path, help="Trusted ANDES generated model-code directory")
    args = parser.parse_args()
    if args.trace and args.trace.resolve() == args.report.resolve():
        parser.error("--trace and --report require distinct paths.")
    report, trace = run_kundur(args.step_s, args.pycode_dir, include_states=args.include_states)
    if args.trace:
        with new_output(args.trace) as temporary:
            trace.to_csv(temporary, index=False)
            report["trace_csv_sha256"] = hashlib.sha256(temporary.read_bytes()).hexdigest()
    with new_output(args.report) as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Assessed {report['eligible_buses']} buses and {len(report['modes'])} in-band oscillatory modes.")


if __name__ == "__main__":
    main()
