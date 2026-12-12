"""Matched hourly AC studies of an incremental, fixed-power-factor load interconnection."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

from .aeg_dispatch import dispatch_metadata, plan_dispatch
from .aeg_interconnection_io import validate_profile
from .aeg_parameters import load_q_from_pf
from .aeg_studies import DemandOverlay, solve_case
from .aeg_workspace import Workspace


SERVED_FRACTIONS = (1.0, 0.75, 0.5, 0.25, 0.0)
Progress = Callable[[int, int, str], None]
ConstraintKey = tuple[str, str]


def demand_for_project(bus_id: int, requested_mw: float, power_factor: float, background_factor: float) -> DemandOverlay:
    """Build the same independent demand overlay for the AC reference and qualified GNN input."""
    if isinstance(bus_id, bool) or not isinstance(bus_id, Integral):
        raise ValueError("Select a source bus number.")
    for value in (requested_mw, background_factor):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
            raise ValueError("Project MW and background factor must be finite and nonnegative.")
    if isinstance(power_factor, bool) or not isinstance(power_factor, Real) or not 0 < power_factor <= 1:
        raise ValueError("Lagging power factor must be greater than zero and at most one.")
    mvar = load_q_from_pf(requested_mw, power_factor, "lagging") if requested_mw else 0.
    return DemandOverlay(int(bus_id), float(background_factor), float(requested_mw), mvar)


def _validate_outages(ws: Workspace, outages: Sequence[str]) -> None:
    if isinstance(outages, (str, bytes)) or not isinstance(outages, Sequence):
        raise ValueError("Supply a list of independent circuit outage IDs.")
    if any(not isinstance(uid, str) for uid in outages) or len(set(outages)) != len(outages):
        raise ValueError("Select distinct circuit outage IDs.")
    allowed = set(ws.case.branches.branch_id)
    for uid in outages:
        if uid not in allowed or not ws.active(uid):
            raise ValueError(f"Select a working in-service circuit for the outage, received {uid!r}.")


def solve_interconnection_snapshot(ws: Workspace, *, bus_id: int, requested_mw: float, power_factor: float,
                                   background_factor: float, outage: str | None = None,
                                   dispatch: str = "fixed") -> dict:
    """Solve one intact or post-outage hour, returning full original-equipment readings for the diagram."""
    demand = demand_for_project(bus_id, requested_mw, power_factor, background_factor)
    if outage is not None:
        _validate_outages(ws, [outage])
    return solve_case(ws.case, ws.edits, limits=ws.limits, parameters=ws.parameters, outage=outage,
                      demand=demand, include_injections=True, dispatch=dispatch)


@dataclass
class _State:
    status: str
    assessment: str
    diagnostics: list[str]
    missing_thermal: int
    missing_voltage: int
    monitored_buses: int
    monitored_branches: int
    unsupplied_buses: int
    unsupplied_mw: float
    violations: dict[ConstraintKey, float]
    voltages: dict[str, float]
    loadings: dict[str, float]
    injections: dict
    extrema: dict
    dispatch_summary: dict | None

    def reading(self, uid: str, kind: str) -> float | None:
        if kind in ("High voltage", "Low voltage"):
            return self.voltages.get(uid)
        if kind == "Thermal loading":
            return self.loadings.get(uid)
        return self.injections.get(uid, {}).get(kind[4:])  # min_/max_ followed by p_mw or q_mvar


def _summarize(report: dict) -> _State:
    limits = report["limits"]
    post = report["outage"] is not None
    violations = {}
    monitored = [r for r in report["buses"] if r["voltage_status"] in ("Low", "In range", "High")
                 and r["vm_pu"] is not None and isfinite(r["vm_pu"]) and r["vm_pu"] > 0]
    rated = [r for r in report["branches"] if r["loading_percent"] is not None and isfinite(r["loading_percent"])]
    for r in monitored:
        if r["voltage_status"] == "Low":
            violations[r["equipment_id"], "Low voltage"] = limits["post_low_pu" if post else "low_pu"]
        elif r["voltage_status"] == "High":
            violations[r["equipment_id"], "High voltage"] = limits["post_high_pu" if post else "high_pu"]
    for r in rated:
        if r["thermal_status"] == "Overloaded":
            violations[r["branch_id"], "Thermal loading"] = limits["thermal_percent"]
    for r in report["source_limit_violations"]:
        violations[r["equipment_id"], r["bound"]] = r["limit"]

    low = min(monitored, key=lambda r: r["vm_pu"], default={})
    high = max(monitored, key=lambda r: r["vm_pu"], default={})
    peak = max(rated, key=lambda r: r["loading_percent"], default={})
    extrema = dict(min_vm_pu=low.get("vm_pu"), min_bus_id=low.get("bus_id"),
                   max_vm_pu=high.get("vm_pu"), max_bus_id=high.get("bus_id"),
                   peak_loading_percent=peak.get("loading_percent"), peak_branch_id=peak.get("branch_id"))

    missing = sum(r["connected_terminals"] > 0 for r in report["branches"]) - len(rated)
    missing_voltage = sum(r["in_service"] and r["nominal_kv"] > limits["min_kv_exclusive"]
                          for r in report["buses"]) - len(monitored)
    missing_source = sum(any(value is None or not isfinite(value) for value in readings.values())
                         for readings in report["generator_injections"].values())
    diagnostics = list(report["diagnostics"])
    if missing:
        diagnostics.append(f"Applicable loading unavailable for {missing} connected circuit(s).")
    if missing_voltage:
        diagnostics.append(f"Voltage unavailable at {missing_voltage} in-service bus(es) inside the monitored kV range.")
    if missing_source:
        diagnostics.append(f"Power injections unavailable for {missing_source} in-service source(s).")
    if not monitored:
        diagnostics.append("No bus voltage was assessed under the selected kV criterion.")
    if not rated:
        diagnostics.append("No circuit loading was assessed for this state.")
    coverage = (report["status"] == "converged" and not missing and not missing_voltage
                and not missing_source and bool(monitored) and bool(rated))
    assessment = ("Constrained" if violations else "Clear") if coverage else "Indeterminate"
    summary = report["summary"]
    return _State(report["status"], assessment, diagnostics, missing, missing_voltage, len(monitored), len(rated),
                  summary["unsupplied_buses"], summary["unsupplied_scheduled_load_mw"], violations,
                  {r["equipment_id"]: r["vm_pu"] for r in monitored},
                  {r["branch_id"]: r["loading_percent"] for r in rated}, report["generator_injections"], extrema,
                  report.get("dispatch_summary"))


def _compare(base: _State, project: _State) -> list[dict]:
    values = []
    for uid, kind in sorted(base.violations.keys() | project.violations.keys()):
        key = (uid, kind)
        limit = project.violations.get(key, base.violations.get(key))
        a, b = base.reading(uid, kind), project.reading(uid, kind)
        if a is None or b is None:
            change = "Unknown"
        elif key not in base.violations:
            change = "New"
        elif key not in project.violations:
            change = "Resolved"
        elif abs(b - limit) > abs(a - limit) + 1e-8:
            change = "Worsened"
        elif abs(b - limit) < abs(a - limit) - 1e-8:
            change = "Improved"
        else:
            change = "Unchanged"
        unit = ("pu" if kind.endswith("voltage") else "%" if kind == "Thermal loading" else
                "MW" if kind.endswith("_mw") else "Mvar")
        values.append(dict(equipment_id=uid, kind=kind, unit=unit, limit=limit, baseline_value=a,
                           project_value=b, change=change, baseline_violated=key in base.violations,
                           project_violated=key in project.violations))
    return values


def _row(base: _State, project: _State, outage: str | None) -> dict:
    constraints = _compare(base, project)
    comparable = base.status == project.status == "converged"
    return dict(outage=outage, base_status=base.status, project_status=project.status,
                baseline_dispatch=base.dispatch_summary, project_dispatch=project.dispatch_summary,
                baseline_assessment=base.assessment, assessment=project.assessment,
                base_peak_loading_percent=base.extrema["peak_loading_percent"], **project.extrema,
                base_min_vm_pu=base.extrema["min_vm_pu"], base_max_vm_pu=base.extrema["max_vm_pu"],
                baseline_violation_count=len(base.violations) if base.status == "converged" else None,
                project_violation_count=len(project.violations) if project.status == "converged" else None,
                new_violation_count=sum(r["change"] == "New" for r in constraints) if comparable else None,
                worsened_violation_count=sum(r["change"] == "Worsened" for r in constraints) if comparable else None,
                monitored_buses=project.monitored_buses, monitored_branches=project.monitored_branches,
                unassessed_in_scope_buses=project.missing_voltage,
                unassessed_energized_branches=project.missing_thermal, unsupplied_buses=project.unsupplied_buses,
                unsupplied_load_mw=project.unsupplied_mw, constraints=constraints,
                diagnostics=project.diagnostics, baseline_diagnostics=base.diagnostics)


def run_interconnection(ws: Workspace, *, bus_id: int, peak_mw: float, power_factor: float,
                        profile: list[dict], outages: list[str], progress: Progress | None = None,
                        dispatch: str = "fixed") -> dict:
    """Screen paired AC hours and find the largest discrete project demand verified across all selected states."""
    # The base network is immutable. Capture its independently editable overlays before a long study
    # so subsequent UI edits cannot silently alter half the time series.
    ws = copy(ws)
    ws.edits, ws.parameters, ws.names = ws.edits.copy(), deepcopy(ws.parameters), ws.names.copy()
    normalized = validate_profile(profile)
    demand = demand_for_project(bus_id, peak_mw, power_factor, 1.)
    if peak_mw <= 0:
        raise ValueError("The proposed project's peak MW must be positive.")
    if not ws.active(f"bus:{demand.bus_id}"):
        raise ValueError("The project bus must be in service in the working case.")
    _validate_outages(ws, outages)
    planner = plan_dispatch(ws.case, ws.edits, ws.parameters, dispatch)
    if planner is not None:
        # The required MW change is linear in total demand, with a fixed online roster.
        # Check both extremes before running any hours. Intermediate relief levels lie between them.
        lowest = min(normalized, key=lambda r: r["background_factor"])
        highest = max(normalized, key=lambda r: planner.base_load * r["background_factor"]
                      + demand.p_mw * r["project_fraction"])
        for item, mw in ((lowest, 0.), (highest, demand.p_mw * highest["project_fraction"])):
            try:
                planner.schedule(item["background_factor"], mw)
            except ValueError as exc:
                raise ValueError(f"Hour {item['hour']} at {mw:g} MW project load. {exc}") from exc
    states = (None, *outages)
    selected_circuits = set(outages)
    started = datetime.now(timezone.utc).isoformat()
    metadata = dict(case_id=ws.case.case_id, case_name=ws.case.name, source_sha256=ws.case.source_sha256,
                    **dispatch_metadata(dispatch),
                    bus_id=demand.bus_id, peak_mw=demand.p_mw, power_factor=float(power_factor),
                    profile=normalized, outages=list(outages), edits=dict(ws.edits), names=dict(ws.names),
                    parameters=deepcopy(ws.parameters), limits=asdict(ws.limits), case_notes=list(ws.case.notes),
                    started_utc=started, runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    served_fractions=list(SERVED_FRACTIONS),
                    assumptions=[
                        "One-hour stationary AC snapshots. Profile scales edited background P/Q loads together. "
                        "The additive project consumes constant PQ at the specified lagging power factor.",
                        "Each single-circuit outage uses the same dispatch rule and post-contingency criteria "
                        "with and without the project. Each tested demand level uses its own pre-outage schedule.",
                        "Clear requires convergence, full supply, assessed voltages under the selected kV criterion, "
                        "thermal coverage for energized circuits, and no declared source P/Q or monitored limit violation.",
                        "Relief is tested in quarter-steps of that hour's project demand at constant power factor. "
                        "The schedule reports the largest tested setpoint clear in every selected state. "
                        "Each hour is independent; customer ramp limits, rebound and storage operations require separate studies."])
    total = len(normalized) * len(states)
    rows, schedule = [], []
    solves = 0

    @lru_cache(maxsize=max(2, min(32, 100_000 // max(1, len(ws.case.buses) + len(ws.case.branches)))))
    def state_at(background: float, mw: float, outage: str | None) -> _State:
        nonlocal solves
        result = solve_interconnection_snapshot(ws, bus_id=demand.bus_id, requested_mw=mw, dispatch=dispatch,
                                                power_factor=power_factor, background_factor=background, outage=outage)
        solves += 1
        if "solver" not in metadata:
            metadata["solver"] = result["solver"]
            metadata["assumptions"].extend(result["assumptions"])
            metadata["outage_connections"] = {
                r["branch_id"]: {"connection_status": r["connection_status"],
                                 "connected_terminals": r["connected_terminals"]}
                for r in result["branches"] if r["branch_id"] in selected_circuits
            }
        return _summarize(result)

    # Retain compact rows for repeated exact profile pairs. No case, solved network, or full solver
    # report survives an iteration. Identical operating points are reusable because controls are fixed.
    @lru_cache(maxsize=64)
    def evaluate(background: float, requested: float, project_fraction: float) -> tuple[list[dict], dict]:
        compared = []
        common = set(SERVED_FRACTIONS)
        for position, outage in enumerate(states, start=1):
            if progress:
                progress(len(rows) + position - 1, total, f"Hour {hour} · assessing {outage or 'intact'}")
            base = state_at(background, 0., outage)
            full = state_at(background, requested, outage)
            row = _row(base, full, outage)
            if outage:
                initial = metadata["outage_connections"][outage]
                if initial["connected_terminals"] < 2:
                    row["diagnostics"] = [*row["diagnostics"],
                        f"{outage} had {initial['connected_terminals']} energized terminal(s) before this outage "
                        f"({initial['connection_status']})."]
            verified = None
            for fraction in SERVED_FRACTIONS:
                tested = full if fraction == 1. else base if fraction == 0. else state_at(
                    background, requested * fraction, outage)
                if tested.assessment == "Clear":
                    verified = fraction
                    break
            relief = None if verified is None else requested * (1 - verified)
            reason = ("Full request verified" if verified == 1 else "Reduced request verified"
                      if verified is not None else "No clear tested setpoint")
            row.update(background_factor=background, project_fraction=project_fraction, requested_mw=requested,
                       requested_mvar=demand.q_mvar * project_fraction,
                       verified_fraction=verified, verified_served_mw=None if verified is None else requested * verified,
                       curtailment_mw=relief, mitigation_status=reason)
            compared.append(row)
            if verified is None:
                common.clear()
            else:
                common = {fraction for fraction in common if fraction <= verified}

        secure = None
        # A lower load can create an overvoltage. Recheck the actual common setpoint
        # on each topology instead of assuming it is safe below that topology's maximum.
        for fraction in SERVED_FRACTIONS:
            if fraction not in common:
                continue
            if all(r["verified_fraction"] == fraction
                   or state_at(background, requested * fraction, r["outage"]).assessment == "Clear" for r in compared):
                secure = fraction
                break
        hourly = dict(requested_mw=requested, verified_served_mw=None if secure is None else requested * secure,
                      curtailment_mw=None if secure is None else requested * (1 - secure),
                      status="Verified" if secure is not None else "No common verified setpoint")
        return compared, hourly

    for item in normalized:
        hour = item["hour"]
        hourly_rows, hourly_schedule = evaluate(item["background_factor"], demand.p_mw * item["project_fraction"],
                                                item["project_fraction"])
        rows.extend(dict(hour=hour, **r) for r in hourly_rows)
        schedule.append(dict(hour=hour, **hourly_schedule))
        if progress:
            progress(len(rows), total, f"Hour {hour} · {len(states)} network state(s)")
    counts = Counter(r["assessment"] for r in rows)
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    summary = dict(hours=len(normalized), network_states=len(states), evaluated_states=len(rows),
                   clear_states=counts["Clear"], constrained_states=counts["Constrained"],
                   indeterminate_states=counts["Indeterminate"], ac_solves=solves,
                   verified_hours=sum(hour["status"] == "Verified" for hour in schedule))
    return dict(schema_version=1, metadata=metadata, summary=summary, rows=rows, schedule=schedule)
