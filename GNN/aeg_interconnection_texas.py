"""Pointwise voltage-classifier verification for a proposed load on synthetic ACTIVSg2000."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any

import pandas as pd

from .activs_geography import DEMO_CASE
from .activs_model import TARGET, load_model
from .activs_source import SOURCE_SHA256, load_activs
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
    if post:
        net.line.at[int(ws._item(outage).pp_index), "in_service"] = False
    # This feature represented total relative real demand during training. Include the project MW.
    scale = float((net.load.p_mw * net.load.scaling).sum() / (base.load.p_mw * base.load.scaling).sum())
    model, contract = load_model(screen_directory("ieee") / "activsg2000-prior-voltage.gmodel")
    scores, _, kv = voltage_scores(model.to(backend), base, net, scale, post, backend)
    reference = solve_interconnection_snapshot(ws, bus_id=inputs["bus_id"], requested_mw=mw,
                                              power_factor=inputs["power_factor"],
                                              background_factor=profile["background_factor"], outage=outage)
    if reference["status"] != "converged":
        raise ValueError(f"The Texas voltage comparison requires a fully supplied AC solution ({reference['status']}).")
    if any(row["pp_table"] == "ext_grid" for row in reference["source_limit_violations"]):
        raise ValueError("The AC reference source exceeds its declared capability for this operating point.")
    readings = pd.DataFrame(reference["buses"]).set_index("bus_id").loc[net.bus.index]
    actual, mask = voltage_screen(readings.vm_pu.to_numpy(), kv, post)
    mask &= kv > limits.min_kv_exclusive
    predicted = decision(scores, contract["validation_cutoff"])
    truth = pd.Series(actual[mask], index=net.bus.index[mask])
    counts = compare_alerts(pd.Series(predicted[mask], index=truth.index), truth)
    metrics = dict(unit="class", mae=None, assessed=int(mask.sum()), **asdict(counts),
                   violation_f1=counts.violation_f1, checkpoint_sha256=contract["artifact_sha256"])
    targets, unavailable = {"voltage": metrics}, {}
    if not post:
        from .aeg_interconnection_tx_thermal import texas_thermal_comparison

        try:
            targets["thermal"] = texas_thermal_comparison(inputs, hour, device, reference)
        except (ValueError, FileNotFoundError) as exc:
            unavailable["thermal"] = str(exc)
    return dict(hour=hour, bus_id=inputs["bus_id"], requested_mw=mw, device=device, outage=outage,
                runtime=execution_device(next(model.parameters()).device),
                source_sha256=ws.case.source_sha256, targets=targets, unavailable=unavailable, voltage_band_pu=band,
                nominal_kv_exclusive_min=max(limits.min_kv_exclusive, TARGET["nominal_kv_exclusive_min"]),
                validation_cutoff=contract["validation_cutoff"],
                missed_bus_ids=net.bus.index[mask & actual & ~predicted].astype(int).tolist(),
                false_alert_bus_ids=net.bus.index[mask & predicted & ~actual].astype(int).tolist(),
                assessment="GNN comparison with AC at one operating point. Localized project loads "
                           "differ from the randomized regional dispatches used to train the checkpoint. "
                           "AC determines the planning and mitigation results.")
