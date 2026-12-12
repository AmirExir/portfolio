"""Pointwise voltage-classifier verification for a proposed load on synthetic ACTIVSg2000."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from math import isfinite
from typing import Any

import pandas as pd

from .activs_geography import DEMO_CASE
from .activs_model import TARGET, load_model
from .activs_source import SOURCE_SHA256, load_activs
from .aeg_dispatch import check_schedule, dispatch_metadata, plan_dispatch, source_limit_message
from .aeg_interconnection import demand_for_project, solve_interconnection_snapshot
from .aeg_workspace import Workspace
from .demo_assets import screen_directory
from .gnn_comparison import compare_alerts
from .gnn_device import checked_device, execution_device
from .ieee_benchmark import voltage_screen
from .predict_activs import decision, voltage_scores


def checked_texas_base(ws: Workspace, states: tuple[str | None, ...]) -> Any:
    """Validate fixed checkpoint inputs and return the independently opened, solved source case."""
    if ws.case.case_id != "activsg2000" or ws.case.source_sha256 != SOURCE_SHA256 or ws.edits or ws.parameters:
        raise ValueError("The Texas project GNN requires the original ACTIVSg2000 working network and dispatch.")
    limits = ws.limits
    for outage in states:
        post = outage is not None
        band = [limits.post_low_pu, limits.post_high_pu] if post else [limits.low_pu, limits.high_pu]
        if band != TARGET["post_opening_limits_pu" if post else "intact_limits_pu"]:
            raise ValueError("The study voltage band differs from the fixed Texas classifier target.")
        if post and ws._item(outage).pp_table != "line":
            raise ValueError("The Texas voltage checkpoint supports an intact network or one selected line outage.")
    base, _ = load_activs(DEMO_CASE)
    for name in ("bus", "line", "impedance", "load", "gen", "sgen", "ext_grid", "shunt", "switch", "trafo"):
        source = base[name]
        if not ws.case.net[name].reindex(columns=source.columns).equals(source):
            raise ValueError(f"The working {name} records differ from the original Texas checkpoint network.")
    return base


def reference_voltage_flags(reference: dict, nominal_kv: pd.Series, min_kv_exclusive: float) -> pd.Series:
    """Classify the accepted AC voltages on the intersection of checkpoint and study bus scopes."""
    if reference["status"] != "converged":
        raise ValueError(f"The Texas voltage comparison requires a fully supplied AC solution ({reference['status']}).")
    violations = reference["source_limit_violations"]
    if violations:
        raise ValueError("AC source outside declared capability. " + source_limit_message(violations[0]))
    if reference.get("dispatch") == "headroom":
        injections = reference["generator_injections"]
        if len(injections) != reference["dispatch_summary"]["online_units"] or any(
                row.get(key) is None or not isfinite(row[key])
                for row in injections.values() for key in ("p_mw", "q_mvar")):
            raise ValueError("The AC solution lacks finite MW or Mvar readings for every scheduled source.")
    active_sources = [source for source in reference["reference_sources"] if source["in_service"]]
    balance = ("p_mw", "q_mvar", "min_p_mw", "max_p_mw", "min_q_mvar", "max_q_mvar")
    if not active_sources or any(source[key] is None or not isfinite(source[key])
                                 for source in active_sources for key in balance):
        raise ValueError("The AC reference source has incomplete injections or capability bounds.")
    readings = pd.DataFrame(reference["buses"]).set_index("bus_id", verify_integrity=True)
    vm = readings.vm_pu.reindex(nominal_kv.index).to_numpy(dtype=float)
    actual, mask = voltage_screen(vm, nominal_kv.to_numpy(), reference["outage"] is not None)
    mask &= nominal_kv.to_numpy() > min_kv_exclusive
    return pd.Series(actual[mask], index=nominal_kv.index[mask])


def texas_voltage_comparison(ws: Workspace, inputs: dict, hour: int, device: str, outage: str | None) -> dict:
    """Compare registered Texas GNNs with AC at a specific project hour and topology."""
    backend = checked_device(device)
    base = checked_texas_base(ws, (outage,))
    post = outage is not None
    limits = ws.limits
    band = [limits.post_low_pu, limits.post_high_pu] if post else [limits.low_pu, limits.high_pu]
    net = deepcopy(base)
    profile = inputs["profile"][hour - 1]
    mw = inputs["peak_mw"] * profile["project_fraction"]
    demand = demand_for_project(inputs["bus_id"], mw, inputs["power_factor"], profile["background_factor"])
    demand.apply(net, {row.equipment_id: row for row in ws.case.equipment.itertuples()})
    dispatch = inputs.get("dispatch", "fixed")
    planner = plan_dispatch(ws.case, ws.edits, ws.parameters, dispatch)
    digest = None
    if planner is not None:
        schedule = planner.schedule(demand.background_factor, demand.p_mw)
        planner.apply(net, schedule)
        digest = planner.digest(schedule)
    if post:
        net.line.at[int(ws._item(outage).pp_index), "in_service"] = False
    # This feature represented total relative real demand during training. Include the project MW.
    scale = float((net.load.p_mw * net.load.scaling).sum() / (base.load.p_mw * base.load.scaling).sum())
    model, contract = load_model(screen_directory("ieee") / "activsg2000-prior-voltage.gmodel")
    scores, _, _ = voltage_scores(model.to(backend), base, net, scale, post, backend)
    reference = solve_interconnection_snapshot(ws, bus_id=inputs["bus_id"], requested_mw=mw,
                                              power_factor=inputs["power_factor"],
                                              background_factor=profile["background_factor"], outage=outage,
                                              dispatch=dispatch)
    check_schedule(dispatch, digest, reference.get("dispatch_summary"))
    truth = reference_voltage_flags(reference, net.bus.vn_kv, limits.min_kv_exclusive)
    predicted = pd.Series(decision(scores, contract["validation_cutoff"]), index=net.bus.index).loc[truth.index]
    counts = compare_alerts(predicted, truth)
    metrics = dict(unit="class", mae=None, assessed=len(truth), **asdict(counts),
                   violation_f1=counts.violation_f1, checkpoint_sha256=contract["artifact_sha256"])
    targets, unavailable = {"voltage": metrics}, {}
    if not post:
        from .aeg_interconnection_tx_thermal import texas_thermal_comparison

        try:
            targets["thermal"] = texas_thermal_comparison(inputs, hour, device, reference)
        except (ValueError, FileNotFoundError) as exc:
            unavailable["thermal"] = str(exc)
    return dict(hour=hour, bus_id=inputs["bus_id"], requested_mw=mw, device=device, outage=outage,
                **dispatch_metadata(dispatch), dispatch_summary=reference.get("dispatch_summary"),
                runtime=execution_device(next(model.parameters()).device),
                source_sha256=ws.case.source_sha256, targets=targets, unavailable=unavailable, voltage_band_pu=band,
                nominal_kv_exclusive_min=max(limits.min_kv_exclusive, TARGET["nominal_kv_exclusive_min"]),
                validation_cutoff=contract["validation_cutoff"],
                missed_bus_ids=truth.index[truth & ~predicted].tolist(),
                false_alert_bus_ids=truth.index[predicted & ~truth].tolist(),
                assessment="GNN comparison with AC at one operating point. Localized project loads "
                           "differ from the randomized regional dispatches used to train the checkpoint. "
                           "AC determines the planning and mitigation results.")
