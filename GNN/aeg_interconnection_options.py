"""Engineering sensitivities for one interconnection report and its source working case."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite
from numbers import Real
from pathlib import Path

import pandas as pd

from .aeg_interconnection import demand_for_project, run_interconnection
from .aeg_workspace import Workspace


def _inputs(ws: Workspace, report: dict) -> dict:
    meta = report["metadata"]
    current = dict(case_id=ws.case.case_id, source_sha256=ws.case.source_sha256,
                   edits=ws.edits, parameters=ws.parameters, limits=asdict(ws.limits))
    if any(meta.get(key) != value for key, value in current.items()):
        raise ValueError("The working case or criteria changed. Run the interconnection study again.")
    if "rating_sensitivity" in meta:
        raise ValueError("Select the original interconnection report for this comparison.")
    inputs = {key: meta[key] for key in ("bus_id", "peak_mw", "power_factor", "profile", "outages")}
    return dict(inputs, dispatch=meta.get("dispatch", "fixed"))


def upratable_branches(ws: Workspace) -> list[str]:
    """List MVA-rated circuits with positive continuous limits in the working case."""
    branches = ws.case.branches
    eligible = branches.rating_basis.eq("mva") & branches.rating_mva.gt(0) & branches.rating_mva.lt(float("inf"))
    return [str(uid) for uid in branches.loc[eligible, "branch_id"] if ws.active(uid)]


def run_uprate(ws: Workspace, report: dict, branch_id: str, increase_percent: float,
               progress: Callable[[int, int, str], None] | None = None) -> dict:
    """Repeat every state with a user-assumed terminal-MVA limit on one circuit."""
    inputs = _inputs(ws, report)
    if branch_id not in upratable_branches(ws):
        raise ValueError("Select an in-service circuit with a qualified continuous MVA rating.")
    if (isinstance(increase_percent, bool) or not isinstance(increase_percent, Real)
            or not isfinite(increase_percent) or increase_percent <= 0):
        raise ValueError("The assumed rating increase must be a positive, finite percentage.")
    branches = ws.case.branches.copy()
    index = branches.index[branches.branch_id.eq(branch_id)][0]
    changed = {}
    for field in ("rating_mva", "emergency_rating_mva"):
        original = branches.at[index, field]
        if pd.notna(original) and isfinite(original) and original > 0:
            original = float(original)
            revised = original * (1.0 + increase_percent / 100)
            if not isfinite(revised):
                raise ValueError("The assumed MVA rating exceeds the finite numerical range.")
            branches.at[index, field] = revised
            changed[field] = {"source_mva": original, "assumed_mva": revised}
    scenario = Workspace(replace(ws.case, branches=branches), edits=ws.edits.copy(),
                         parameters=ws.parameters.copy(), names=ws.names.copy(), limits=ws.limits)
    revised = run_interconnection(scenario, **inputs, progress=progress)
    revised["metadata"]["parent_study_started_utc"] = report["metadata"]["started_utc"]
    revised["metadata"]["rating_sensitivity"] = dict(
        branch_id=branch_id, increase_percent=increase_percent, rating_changes=changed,
        assumption="Rating-only sensitivity. Source impedance, controls and dispatch settings are retained. "
                   "An engineer must establish feasibility and the applicable equipment ratings.")
    return revised


def feeder_crosscheck(ws: Workspace, report: dict, hour: int, device: str) -> dict:
    """Compare both fixed-topology feeder GNNs against independent AC at one project hour."""
    from .aeg_gnn import screen_working_case
    from .gnn_comparison import compare_alerts

    inputs = _inputs(ws, report)
    if type(hour) is not int or not 1 <= hour <= len(inputs["profile"]):
        raise ValueError("Select an hour from the completed interconnection study.")
    row = inputs["profile"][hour - 1]
    mw = inputs["peak_mw"] * row["project_fraction"]
    demand = demand_for_project(inputs["bus_id"], mw, inputs["power_factor"], row["background_factor"])
    targets = {}
    for target in ("voltage", "thermal"):
        check = screen_working_case(ws, target, device, demand=demand)
        data = check.rows
        if "ac_value" not in data:
            raise ValueError(f"The independent intact AC solve could not verify hour {hour}.")
        counts = compare_alerts(data.gnn_violation, data.ac_violation)
        errors = data.loc[data.monitored, "gnn_minus_ac"].abs()
        targets[target] = dict(unit=check.metadata["unit"], mae=float(errors.mean()) if len(errors) else None,
                               assessed=len(errors), **asdict(counts), violation_f1=counts.violation_f1,
                               checkpoint_sha256=check.metadata["model_sha256"])
    return dict(hour=hour, bus_id=inputs["bus_id"], requested_mw=mw, device=device, targets=targets,
                runtime=check.metadata["runtime"],
                source_sha256=ws.case.source_sha256, working_case_sha256=check.metadata["working_case_sha256"],
                assessment="Single intact operating point. AC determines all outage and mitigation decisions.")


def project_crosscheck(ws: Workspace, report: dict, hour: int, device: str, outage: str | None = None) -> dict:
    """Select the case-specific model and compare its decisions with AC for one studied state."""
    if ws.case.case_id == "activsg2000":
        from .aeg_dispatch import check_schedule
        from .aeg_interconnection_texas import texas_voltage_comparison

        inputs = _inputs(ws, report)
        if type(hour) is not int or not 1 <= hour <= len(inputs["profile"]):
            raise ValueError("Select an hour from the completed interconnection study.")
        if outage is not None and outage not in inputs["outages"]:
            raise ValueError("Select an outage included in this interconnection study.")
        result = texas_voltage_comparison(ws, inputs, hour, device, outage)
        studied = next(row for row in report["rows"] if row["hour"] == hour and row["outage"] == outage)
        digest = (studied.get("project_dispatch") or {}).get("schedule_sha256")
        check_schedule(inputs["dispatch"], digest, result.get("dispatch_summary"))
        adapter = "aeg_interconnection_texas.py"
    else:
        if outage is not None:
            raise ValueError("The feeder GNN requires the intact network.")
        result = feeder_crosscheck(ws, report, hour, device)
        adapter = "aeg_gnn.py"
    meta = report["metadata"]
    result.update(case_id=ws.case.case_id, outage=outage, peak_mw=meta["peak_mw"],
                  power_factor=meta["power_factor"], hourly_input=meta["profile"][hour - 1].copy(),
                  working_edits=meta["edits"], working_parameters=meta["parameters"], study_limits=meta["limits"],
                  study_solver=meta["solver"], source_study_started_utc=meta["started_utc"],
                  verified_utc=datetime.now(timezone.utc).isoformat(),
                  adapter_sha256=sha256(Path(__file__).with_name(adapter).read_bytes()).hexdigest())
    return result
