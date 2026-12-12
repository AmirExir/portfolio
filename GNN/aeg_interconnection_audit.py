"""Paired AC verification of recorded synthetic Texas voltage alerts at sampled hours."""
from __future__ import annotations

import json
from copy import copy, deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from random import Random

import pandas as pd

from .activs_model import TARGET, feature_hashes
from .aeg_dispatch import check_schedule, dispatch_metadata, plan_dispatch
from .aeg_interconnection import Progress, solve_interconnection_snapshot
from .aeg_interconnection_io import validate_profile
from .aeg_interconnection_texas import checked_texas_base, reference_voltage_flags
from .aeg_workspace import Workspace
from .gnn_comparison import AlertComparison, compare_alerts
from .ieee_benchmark import voltage_screen


def _metrics(counts: AlertComparison) -> dict:
    predicted = counts.detected + counts.false_alerts
    positives = counts.detected + counts.missed
    return dict(**asdict(counts), precision=counts.detected / predicted if predicted else None,
                recall=counts.detected / positives if positives else None, violation_f1=counts.violation_f1)


def _aggregate(rows: list[dict]) -> dict:
    accepted = [r for r in rows if r["status"] == "accepted"]

    def pooled(metrics: list[dict]) -> dict:
        return _metrics(AlertComparison(**{
            field: sum(row[field] for row in metrics) for field in ("detected", "false_alerts", "missed", "in_range")
        }))

    return dict(attempted_states=len(rows), accepted_states=len(accepted), rejected_states=len(rows) - len(accepted),
                assessed_bus_states=sum(r["assessed_bus_states"] for r in accepted),
                **pooled(accepted), intact_prior=pooled([r["intact_prior"] for r in accepted]))


def _selected_predictions(screen: dict, hours: list[int], states: tuple[str | None, ...], profile: list[dict],
                          monitored: pd.Index) -> dict:
    """Require exactly one matching recorded decision set for every requested hour and topology."""
    wanted = {(hour, outage) for hour in hours for outage in states}
    decisions = {}
    groups = screen["alert_bus_sets"]
    scope = set(monitored)
    for row in screen["rows"]:
        key = row["hour"], row["outage"]
        if key not in wanted:
            continue
        if key in decisions:
            raise ValueError("The voltage screen contains a duplicate sampled hour and network state.")
        group = row["alert_set"]
        if type(group) is not int or not 0 <= group < len(groups):
            raise ValueError("The recorded voltage alert set is unavailable.")
        ids = groups[group]
        if len(ids) != row["alert_buses"] or len(set(ids)) != len(ids) or not scope.issuperset(ids):
            raise ValueError("The recorded voltage alerts disagree with the screened bus count or monitoring scope.")
        expected_mw = screen["metadata"]["peak_mw"] * profile[row["hour"] - 1]["project_fraction"]
        if row["requested_mw"] != expected_mw:
            raise ValueError("The recorded candidate demand differs from the screened hourly profile.")
        decisions[key] = ids, row.get("schedule_sha256")
    if decisions.keys() != wanted:
        raise ValueError("The voltage screen is missing a sampled hour or network state.")
    return decisions


def audit_voltage_timeline(ws: Workspace, screen: dict, *, sample_hours: int, seed: int,
                           progress: Progress | None = None) -> dict:
    """Draw hours uniformly without replacement and verify stored alerts across each screened topology."""
    started = datetime.now(timezone.utc).isoformat()
    meta = screen["metadata"]
    profile = validate_profile(meta["profile"])
    if type(sample_hours) is not int or not 1 <= sample_hours <= len(profile):
        raise ValueError(f"Select between 1 and {len(profile)} sample hours.")
    if type(seed) is not int or seed < 0:
        raise ValueError("The sampling seed must be a nonnegative integer.")
    # The native desk runs this on a worker. Capture the working inputs once for all AC solves.
    ws = copy(ws)
    ws.edits, ws.parameters = ws.edits.copy(), deepcopy(ws.parameters)
    if (meta["case_id"] != ws.case.case_id or meta["source_sha256"] != ws.case.source_sha256
            or meta["limits"] != asdict(ws.limits) or meta["checkpoint_target"] != TARGET):
        raise ValueError("The working case, voltage target or study criteria differ from the voltage screen.")
    states = (None, *meta["outages"])
    if len(set(states)) != len(states):
        raise ValueError("The voltage screen must identify distinct network states.")
    base = checked_texas_base(ws, states)
    kv = base.bus.vn_kv
    monitored = kv.index[kv > max(ws.limits.min_kv_exclusive, TARGET["nominal_kv_exclusive_min"])]
    if len(monitored) == 0 or len(monitored) != meta["assessed_buses"]:
        raise ValueError("The recorded voltage screen disagrees with the AC monitoring scope.")
    hours = sorted(Random(seed).sample(range(1, len(profile) + 1), sample_hours))
    decisions = _selected_predictions(screen, hours, states, profile, monitored)
    dispatch = meta.get("dispatch", "fixed")
    planner = plan_dispatch(ws.case, ws.edits, ws.parameters, dispatch)
    # Verify the entire selected sample before incurring the cost of any project power flows.
    for hour in hours:
        item = profile[hour - 1]
        expected = None
        if planner is not None:
            schedule = planner.schedule(item["background_factor"], meta["peak_mw"] * item["project_fraction"])
            expected = planner.summary(schedule)
        for outage in states:
            check_schedule(dispatch, decisions[hour, outage][1], expected)

    # Use the same fixed intact-voltage persistence baseline as the transmission benchmark.
    prior_vm = base.res_bus.vm_pu.loc[kv.index].to_numpy()
    priors = {}
    for post in {s is not None for s in states}:
        flags, _ = voltage_screen(prior_vm, kv.to_numpy(), post)
        priors[post] = pd.Series(flags, index=kv.index).loc[monitored]

    rows = []
    for hour in hours:
        item = profile[hour - 1]
        mw = meta["peak_mw"] * item["project_fraction"]
        for outage in states:
            if progress:
                progress(len(rows), len(decisions), f"Verifying hour {hour} · {outage or 'intact network'}")
            reference = solve_interconnection_snapshot(
                ws, bus_id=meta["bus_id"], requested_mw=mw, power_factor=meta["power_factor"],
                background_factor=item["background_factor"], outage=outage, dispatch=dispatch)
            ids, digest = decisions[hour, outage]
            check_schedule(dispatch, digest, reference.get("dispatch_summary"))
            row = dict(**item, outage=outage, requested_mw=mw, predicted_bus_ids=list(ids),
                       dispatch_summary=reference.get("dispatch_summary"),
                       ac_status=reference["status"], diagnostics=reference["diagnostics"],
                       reference_sources=reference["reference_sources"],
                       source_limit_violations=reference["source_limit_violations"])
            try:
                truth = reference_voltage_flags(reference, kv, ws.limits.min_kv_exclusive)
            except ValueError as exc:
                row.update(status="rejected", reason=str(exc), assessed_bus_states=0)
            else:
                predicted = pd.Series(monitored.isin(ids), index=monitored)
                row.update(status="accepted", reason=None, assessed_bus_states=len(truth),
                           **_metrics(compare_alerts(predicted, truth)),
                           missed_bus_ids=truth.index[truth & ~predicted].tolist(),
                           false_alert_bus_ids=truth.index[predicted & ~truth].tolist(),
                           intact_prior=_metrics(compare_alerts(priors[outage is not None], truth)))
            rows.append(row)
    if progress:
        progress(len(rows), len(rows), "Sampled AC verification complete")
    metadata = {k: meta[k] for k in ("case_id", "source_sha256", "bus_id", "peak_mw", "power_factor", "limits",
                                    "outages", "checkpoint_sha256", "checkpoint_target", "cutoff", "assessed_buses")}
    metadata.update(**dispatch_metadata(dispatch), seed=seed, selected_hours=hours, profile_hours=len(profile),
                    sampling="Uniform hours without replacement, paired across every screened topology.",
                    assumptions=reference["assumptions"],
                    reference_acceptance="Fully supplied, converged AC with positive finite bus voltages, "
                                         "complete reference capability data and no declared source P/Q violations. "
                                         "Headroom dispatch also requires all scheduled unit readings.",
                    baseline="Unchanged solved intact base voltages classified against each topology's band.",
                    screen_started_utc=meta["started_utc"], screen_runner_sha256=meta["runner_sha256"],
                    screen_device=screen["summary"]["device"], screen_torch_version=meta["torch_version"],
                    screen_sha256=sha256(json.dumps(screen, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                    solver=reference["solver"], audit_runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    reference_adapter_sha256=sha256(
                        Path(__file__).with_name("aeg_interconnection_texas.py").read_bytes()).hexdigest(),
                    reference_pipeline_sha256=feature_hashes(),
                    started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat())
    rejected_hours = {r["hour"] for r in rows if r["status"] != "accepted"}
    summary = dict(sampled_hours=sample_hours, fully_accepted_hours=sample_hours - len(rejected_hours),
                   **_aggregate(rows))
    return dict(schema_version=1, metadata=metadata, rows=rows, summary=summary,
                by_topology=[dict(outage=state, **_aggregate([r for r in rows if r["outage"] == state]))
                             for state in states])
