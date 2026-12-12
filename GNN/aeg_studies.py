"""Balanced steady-state AC studies on independent copies of the selected AEGLab case."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from math import hypot, isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
import pandas as pd
import pandapower as pp
from pandapower.topology import unsupplied_buses

from .ac_solver_settings import SOLVER
from .aeg_dispatch import dispatch_assumption, dispatch_metadata, plan_dispatch
from .aeg_parameters import apply_parameters
from .activs_source import SOURCE_SHA256 as ACTIVS_SHA256

if TYPE_CHECKING:
    from .aeg_case import AegCase

_OPTIONS = dict(SOLVER, trafo_model="t", trafo_loading="current", lightsim2grid=False,
                distributed_slack=False, voltage_depend_loads=True)
_SIDES = {"line": ("from", "to"), "impedance": ("from", "to"), "trafo": ("hv", "lv")}
_VOLTAGE_EPSILON = 1e-8


@dataclass(frozen=True)
class StudyLimits:
    """Absolute voltage (pu), thermal loading (%) and nominal monitoring scope (kV)."""

    low_pu: float = 0.95
    high_pu: float = 1.05
    post_low_pu: float = 0.90
    post_high_pu: float = 1.05
    thermal_percent: float = 100.0
    min_kv_exclusive: float = 0.0
    post_rating: str = "continuous"

    def __post_init__(self) -> None:
        numbers = (self.low_pu, self.high_pu, self.post_low_pu, self.post_high_pu,
                   self.thermal_percent, self.min_kv_exclusive)
        if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) for x in numbers):
            raise ValueError("Study limits must be finite numbers.")
        if not (0 < self.low_pu < self.high_pu and 0 < self.post_low_pu < self.post_high_pu):
            raise ValueError("Each voltage range must have a positive lower bound below its upper bound.")
        if self.thermal_percent <= 0 or self.min_kv_exclusive < 0:
            raise ValueError("Thermal threshold must be positive and the nominal kV cutoff nonnegative.")
        if self.post_rating not in ("continuous", "emergency"):
            raise ValueError("Post-contingency rating must be continuous or emergency.")


@dataclass(frozen=True)
class DemandOverlay:
    """Scale existing load records and add one constant-PQ consuming project to a source bus."""

    bus_id: int
    background_factor: float
    p_mw: float
    q_mvar: float

    def apply(self, net: Any, inventory: dict) -> int | None:
        """Apply demand to the solver's private copy after working edits, returning the project load index."""
        if isinstance(self.bus_id, bool) or not isinstance(self.bus_id, Integral):
            raise ValueError("Select a source bus number for the project.")
        bus = inventory.get(f"bus:{self.bus_id}")
        if bus is None or not net.bus.at[bus.pp_index, "in_service"]:
            raise ValueError("The project bus must exist and be in service in the working case.")
        for value in (self.background_factor, self.p_mw, self.q_mvar):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError("Demand multipliers and project MW/Mvar must be finite and nonnegative.")
        net.load["scaling"] = net.load.scaling * self.background_factor
        if self.p_mw == self.q_mvar == 0:
            return None
        return pp.create_load(net, int(bus.pp_index), p_mw=self.p_mw, q_mvar=self.q_mvar,
                              name="Interconnection study project")


def contingency_batch_limit(case: AegCase) -> int:
    """Limit retained full-detail reports to approximately 40,000 bus/branch rows per batch."""
    return max(1, min(100, 40_000 // max(1, len(case.buses) + len(case.branches))))


@lru_cache(maxsize=1)
def _implementation_hash() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


def _number(value: Any) -> float | None:
    return float(value) if pd.notna(value) and isfinite(float(value)) else None


def _set_service(net: Any, table: str, index: int, active: bool) -> None:
    net[table].at[index, "closed" if table == "switch" else "in_service"] = active


def _validate_selection(case: AegCase, edits: Mapping[str, bool], outages: Sequence[str]) -> dict:
    inventory = {row.equipment_id: row for row in case.equipment.itertuples()}
    for uid, active in edits.items():
        if uid not in inventory or not isinstance(active, (bool, np.bool_)):
            raise ValueError(f"Invalid service edit {uid!r}. Select an equipment ID and a boolean status.")
    if isinstance(outages, str) or len(set(outages)) != len(outages):
        raise ValueError("Select distinct equipment IDs for independent contingencies.")
    for uid in outages:
        if uid not in inventory:
            raise ValueError(f"Unknown contingency equipment {uid!r}.")
        if not edits.get(uid, inventory[uid].in_service):
            raise ValueError(f"{uid} is already out of service or open in the edited base case.")
    return inventory


def _bus_results(case: AegCase, net: Any, disconnected: set[int], solved: bool,
                 limits: StudyLimits, post: bool) -> list[dict]:
    low = limits.post_low_pu if post else limits.low_pu
    high = limits.post_high_pu if post else limits.high_pu
    rows = []
    for bus in case.buses.itertuples():
        i = bus.pp_index
        active = bool(net.bus.at[i, "in_service"])
        vm = angle = None
        if not active:
            status = "Out of service"
        elif i in disconnected:
            status = "Unsupplied"
        elif not solved:
            status = "Unavailable"
        else:
            vm = _number(net.res_bus.at[i, "vm_pu"])
            angle = _number(net.res_bus.at[i, "va_degree"])
            if vm is None or angle is None or vm <= 0:
                status = "Unavailable"
            elif bus.nominal_kv <= limits.min_kv_exclusive:
                status = "Outside kV scope"
            elif vm < low - _VOLTAGE_EPSILON:
                status = "Low"
            elif vm > high + _VOLTAGE_EPSILON:
                status = "High"
            else:
                status = "In range"
        rows.append(dict(equipment_id=bus.equipment_id, bus_id=int(bus.bus_id), name=str(bus.name),
                         nominal_kv=float(bus.nominal_kv), in_service=active, vm_pu=vm,
                         angle_degree=angle, voltage_status=status))
    return rows


def _branch_results(case: AegCase, net: Any, buses: list[dict], solved: bool,
                    limits: StudyLimits, post: bool) -> list[dict]:
    source_id = dict(zip(case.buses.pp_index, case.buses.bus_id))
    bus_status = {row["bus_id"]: row["voltage_status"] for row in buses}
    open_terminals = {(s.et, int(s.element), int(source_id[s.bus])) for s in net.switch.itertuples()
                      if not s.closed and s.et in ("l", "t")}
    use_emergency = post and limits.post_rating == "emergency"
    rows = []
    # Build one lookup per table. Series construction per circuit is costly on larger cases.
    physical = {table: net[table].to_dict("index") for table in _SIDES}
    results = {table: net["res_" + table].to_dict("index") for table in _SIDES} if solved else {}
    for branch in case.branches.itertuples():
        table, index = branch.pp_table, branch.pp_index
        if table not in _SIDES:
            raise ValueError(f"Unsupported two-terminal branch table {table!r}.")
        first, second = _SIDES[table]
        native = physical[table][index]
        ends = (int(branch.from_bus), int(branch.to_bus))
        native_ends = (int(source_id[native[first + "_bus"]]), int(source_id[native[second + "_bus"]]))
        if native_ends == ends[::-1]:
            first, second = second, first
        elif native_ends != ends:
            raise ValueError(f"Source endpoints disagree with solver terminals on {branch.branch_id}.")
        active = bool(native["in_service"])
        statuses = [bus_status[b] for b in ends]
        kind = {"line": "l", "trafo": "t"}.get(table)
        switched_open = [(kind, index, b) in open_terminals for b in ends]
        terminal_connected = [status not in ("Unsupplied", "Out of service") and not switch
                              for status, switch in zip(statuses, switched_open)]
        if not active:
            connection = "Out of service"
        elif any(switched_open):
            connection = "Open switch"
        elif "Out of service" in statuses:
            connection = "Bus out of service"
        elif "Unsupplied" in statuses:
            connection = "Unsupplied"
        else:
            connection = "Connected"
        rating = _number(branch.emergency_rating_mva if use_emergency else branch.rating_mva)
        if rating is not None and rating <= 0:
            rating = None
        basis = "mva" if use_emergency else str(branch.rating_basis)
        if basis not in ("mva", "current", "transformer"):
            raise ValueError(f"Unsupported thermal rating basis {basis!r} on {branch.branch_id}.")
        p1 = q1 = p2 = q2 = terminal_mva = loading = current_from = current_to = None
        if solved and active and any(terminal_connected):
            result = results[table][index]
            p1, q1, p2, q2 = (_number(result[col]) for col in
                              (f"p_{first}_mw", f"q_{first}_mvar", f"p_{second}_mw", f"q_{second}_mvar"))
            current_from = _number(result.get(f"i_{first}_ka"))
            current_to = _number(result.get(f"i_{second}_ka"))
            # Each physically connected terminal must have a finite result. A one-end-open
            # circuit can remain energized and its charging current can still use ampacity.
            powers = [(p, q) for (p, q), connected in zip(((p1, q1), (p2, q2)), terminal_connected)
                      if connected]
            if all(p is not None and q is not None for p, q in powers):
                terminal_mva = max(hypot(p, q) for p, q in powers)
                if rating is not None:
                    loading = (100 * terminal_mva / rating if basis == "mva"
                               else _number(result.get("loading_percent")))
        if not active:
            thermal = "Out of service"
        elif connection == "Unsupplied" and not any(terminal_connected):
            thermal = "Unsupplied"
        elif not solved or connection == "Connected" and terminal_mva is None:
            thermal = "Unavailable"
        elif loading is not None and loading > limits.thermal_percent + 1e-8:
            thermal = "Overloaded"
        elif connection in ("Open switch", "Bus out of service"):
            thermal = "Open switch" if connection == "Open switch" else "Out of service"
        elif rating is None:
            thermal = "Unrated"
        else:
            thermal = "In range" if loading is not None else "Unavailable"
        source_row = getattr(branch, "source_row", None)
        circuit_id = getattr(branch, "circuit_id", None)
        ampacity = native["max_i_ka"] * native["df"] * native["parallel"] if basis == "current" else None
        rows.append(dict(equipment_id=branch.branch_id, branch_id=branch.branch_id, kind=str(branch.kind),
                         pp_table=table, pp_index=int(index), source_row=int(source_row) if pd.notna(source_row) else None,
                         circuit_id=str(circuit_id) if pd.notna(circuit_id) else None,
                         from_bus=ends[0], to_bus=ends[1], in_service=active, connection_status=connection,
                         connected_terminals=sum(terminal_connected) if active else 0,
                         p_from_mw=p1, q_from_mvar=q1, p_to_mw=p2, q_to_mvar=q2, terminal_max_mva=terminal_mva,
                         i_from_ka=current_from, i_to_ka=current_to, rating_ka=_number(ampacity),
                         rating_type="emergency" if use_emergency else "continuous", rating_mva=rating,
                         rating_basis=basis, loading_percent=loading, thermal_status=thermal))
    return rows


def _source_limits(net: Any, solved: bool) -> list[dict]:
    violations = []
    if solved:
        for table in ("ext_grid", "gen", "sgen"):
            equipment = net[table]
            result = net["res_" + table]
            for col in ("p_mw", "q_mvar"):
                for bound in ("min", "max"):
                    field = f"{bound}_{col}"
                    if field not in equipment:
                        continue
                    measured, limit = result[col], equipment[field]
                    flagged = (measured < limit - 1e-6 if bound == "min" else measured > limit + 1e-6)
                    supplied = equipment.bus.map(net.res_bus.vm_pu).notna()
                    for i in equipment.index[flagged & equipment.in_service & supplied]:
                        key = equipment.at[i, "source_key"] if "source_key" in equipment else None
                        uid = str(key) if pd.notna(key) else f"{table}:{i}"
                        violations.append(dict(equipment_id=uid, pp_table=table, pp_index=int(i),
                                               quantity=col, measured=float(measured[i]),
                                               bound=field, limit=float(limit[i])))
    return violations


def _references(case: AegCase, net: Any, solved: bool) -> list[dict]:
    """Report the actual reference balance alongside available source bounds and identifiers."""
    source_buses = case.buses.set_index("pp_index").bus_id
    rows = []
    for table in ("ext_grid", "gen"):
        devices = net[table] if table == "ext_grid" else net.gen.loc[net.gen.slack]
        for i, ref in devices.iterrows():
            supplied = (solved and ref.in_service and bool(net.bus.at[ref.bus, "in_service"])
                        and pd.notna(net.res_bus.at[ref.bus, "vm_pu"]))
            key = ref.get("source_key")
            limits = {f"{side}_{q}": _number(ref.get(f"{side}_{q}"))
                      for side in ("min", "max") for q in ("p_mw", "q_mvar")}
            result = {q: _number(net["res_" + table].at[i, q]) if supplied else None for q in ("p_mw", "q_mvar")}
            rows.append(dict(equipment_id=str(key) if pd.notna(key) else f"{table}:{i}",
                             bus_id=int(source_buses.at[ref.bus]), in_service=bool(ref.in_service), **result, **limits))
    return rows


def _device_bus_injections(case: AegCase, net: Any, solved: bool, project_load: int | None = None) -> dict:
    """Read energized one-terminal device results, positive when injecting into their bus."""
    readings = {}
    if not solved:
        return readings
    supplied = net.bus.index[net.bus.in_service & net.res_bus.vm_pu.gt(0)]
    # pandapower uses generator signs for sources and consumer signs for loads and shunts.
    for table, sign in (("ext_grid", 1), ("gen", 1), ("sgen", 1), ("load", -1), ("shunt", -1)):
        devices = net[table]
        active = devices.index[devices.in_service & devices.bus.isin(supplied)]
        ids = case.equipment.loc[case.equipment.pp_table.eq(table)].set_index("pp_index").equipment_id
        results = sign * net["res_" + table].loc[active, ["p_mw", "q_mvar"]]
        for index, p_mw, q_mvar in results.itertuples():
            uid = "interconnection:project" if table == "load" and index == project_load else str(ids.at[index])
            readings[uid] = {"p_mw": _number(p_mw), "q_mvar": _number(q_mvar)}
    return readings


def solve_case(case: AegCase, edits: Mapping[str, bool] | None = None, *, limits: StudyLimits | None = None,
               outage: str | None = None, parameters: Mapping[str, Mapping[str, float | None]] | None = None,
               include_injections: bool = False, include_device_readings: bool = False,
               demand: DemandOverlay | None = None, dispatch: str = "fixed") -> dict:
    """Solve one model copy, retaining original IDs, explicit unsupplied buses and applied ratings."""
    limits = limits or StudyLimits()
    edits = {} if edits is None else dict(edits)
    inventory = _validate_selection(case, edits, [] if outage is None else [outage])
    net = deepcopy(case.net)
    setpoints = apply_parameters(net, inventory, {} if parameters is None else parameters)
    changes = edits if outage is None else {**edits, outage: False}
    for uid, active in changes.items():
        equipment = inventory[uid]
        _set_service(net, equipment.pp_table, equipment.pp_index, bool(active))
    project_load = demand.apply(net, inventory) if demand is not None else None
    planner = plan_dispatch(case, edits, setpoints, dispatch)
    if planner is not None:
        if demand is None or (outage is not None and inventory[outage].pp_table not in _SIDES):
            raise ValueError("Sharing MW by headroom requires hourly demand and an intact or circuit-outage state.")
        schedule = planner.schedule(demand.background_factor, demand.p_mw)
        planner.apply(net, schedule)
    # This controlled runner uses its recorded options, including for imported cases.
    net.user_pf_options = {}
    disconnected = unsupplied_buses(net, respect_switches=True)
    active_buses = set(net.bus.index[net.bus.in_service])
    solved = False
    diagnostics = []
    if active_buses - disconnected:
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", RuntimeWarning)
                pp.runpp(net, **_OPTIONS)
            diagnostics.extend(dict.fromkeys(str(w.message) for w in captured if issubclass(w.category, RuntimeWarning)))
            supplied_results = net.res_bus.loc[sorted(active_buses - disconnected), ["vm_pu", "va_degree"]]
            solved = (bool(net.converged) and np.isfinite(supplied_results.to_numpy()).all()
                      and (supplied_results.vm_pu > 0).all())
            if not solved:
                diagnostics.append("The solver did not return a finite AC state for every supplied bus.")
        except (pp.LoadflowNotConverged, UserWarning, np.linalg.LinAlgError, ArithmeticError, ValueError) as error:
            diagnostics.append(f"{type(error).__name__}: {error}")
        status = ("partial supply" if disconnected else "converged") if solved else "failed"
    else:
        status = "unsupplied"
        diagnostics.append("No in-service bus is connected to an active AC reference source.")
    post = outage is not None
    buses = _bus_results(case, net, disconnected, solved, limits, post)
    branches = _branch_results(case, net, buses, solved, limits, post)
    source_violations = _source_limits(net, solved)
    unsupplied_load = net.load.loc[net.load.in_service & net.load.bus.isin(disconnected)]
    summary = dict(low_buses=sum(b["voltage_status"] == "Low" for b in buses),
                   high_buses=sum(b["voltage_status"] == "High" for b in buses),
                   unsupplied_buses=len(disconnected), out_of_service_buses=len(buses) - len(active_buses),
                   unsupplied_scheduled_load_mw=float((unsupplied_load.p_mw * unsupplied_load.scaling).sum()),
                   unsupplied_scheduled_load_mvar=float((unsupplied_load.q_mvar * unsupplied_load.scaling).sum()),
                   monitored_buses=sum(b["voltage_status"] in ("Low", "High", "In range") for b in buses),
                   overloaded_branches=sum(b["thermal_status"] == "Overloaded" for b in branches),
                   unrated_branches=sum(b["rating_mva"] is None for b in branches),
                   monitored_branches=sum(b["loading_percent"] is not None for b in branches),
                   source_limit_violations=len(source_violations))
    if disconnected:
        diagnostics.append(f"{len(disconnected)} in-service bus(es) lack a connection to a reference source.")
    if summary["unrated_branches"]:
        diagnostics.append(f"{summary['unrated_branches']} circuit(s) lack an applicable positive rating.")
    if source_violations:
        diagnostics.append(f"Solved injections exceed {len(source_violations)} declared source P/Q limit(s).")
    if case.source_sha256 == ACTIVS_SHA256 and any(
            inventory[k].pp_table in ("gen", "sgen", "ext_grid") for k in changes):
        diagnostics.append("Source unit controls follow the converted ACTIVS benchmark. Changing a generator's "
                           "status does not transfer voltage regulation or angle reference to a co-located unit.")
    report = dict(case_id=case.case_id, case_name=case.name, source_sha256=case.source_sha256,
                created_utc=datetime.now(timezone.utc).isoformat(), scenario="post-contingency" if post else "base",
                edits={k: bool(v) for k, v in edits.items()}, parameters=setpoints, outage=outage, status=status,
                solver=dict(engine="pandapower", version=pp.__version__, options=_OPTIONS.copy(),
                            runner_sha256=_implementation_hash(), base_mva=float(net.sn_mva), frequency_hz=float(net.f_hz)),
                limits=asdict(limits), voltage_comparison_tolerance_pu=_VOLTAGE_EPSILON,
                assumptions=["Balanced positive-sequence AC Newton–Raphson. Fixed taps and shunt steps, no corrective switching.",
                             dispatch_assumption(dispatch),
                             "Generator reactive limits enabled. Declared P/Q bounds checked separately from convergence.",
                             "Current and transformer loading use pandapower current utilization. MVA loading uses the largest energized terminal MVA.",
                             "Unsupplied scheduled load sums nominal P/Q times scaling for active loads on islands without a reference. Loads explicitly removed or on out-of-service buses are excluded.",
                             "An unsupplied bus has no solved voltage. Selected N−1 outages are independent of one another."],
                case_notes=list(case.notes), summary=summary, diagnostics=diagnostics,
                reference_sources=_references(case, net, solved), source_limit_violations=source_violations,
                buses=buses, branches=branches)
    if demand is not None:
        report.update(dispatch_metadata(dispatch))
        if planner is not None:
            report["dispatch_summary"] = planner.summary(schedule)
        report["demand_overlay"] = asdict(demand)
        report["assumptions"].append("Background multiplier applies to edited load MW and Mvar via source scaling. "
                                     "The additive project is constant PQ, independently of the background multiplier.")
    if include_device_readings:
        report["device_bus_injections"] = _device_bus_injections(case, net, solved, project_load)
        report["assumptions"].append("Device bus injections are solved MW and Mvar, positive into the device's bus.")
    if include_injections:
        # pandapower can fill isolated sources with zeros. Only a supplied terminal
        # can establish a genuine zero injection, including for EPC snapshots.
        supplied = active_buses - disconnected
        injections = {}
        for uid, item in inventory.items():
            table, index = item.pp_table, item.pp_index
            if not solved or table not in ("ext_grid", "gen", "sgen") or not net[table].at[index, "in_service"]:
                continue
            energized = net[table].at[index, "bus"] in supplied
            injections[uid] = {key: _number(net["res_" + table].at[index, key]) if energized else None
                               for key in ("p_mw", "q_mvar")}
        report["generator_injections"] = injections
    return report


def run_contingencies(case: AegCase, edits: Mapping[str, bool] | None, outages: Sequence[str],
                      *, limits: StudyLimits | None = None, parameters: Mapping[str, Mapping[str, float | None]] | None = None,
                      include_device_readings: bool = False) -> list[dict]:
    """Run selected single outages independently on the same edited base, in requested order."""
    if not outages:
        raise ValueError("Select at least one equipment ID for a contingency study.")
    maximum = contingency_batch_limit(case)
    if len(outages) > maximum:
        raise ValueError(f"Select at most {maximum} outages per batch on this case.")
    _validate_selection(case, edits or {}, outages)
    return [solve_case(case, edits, limits=limits, outage=uid, parameters=parameters,
                       include_device_readings=include_device_readings) for uid in outages]
