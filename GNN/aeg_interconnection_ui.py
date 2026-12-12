"""Interactive hourly large-load interconnection studies on the active AC working case."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
import json
from time import monotonic
from typing import Any

import pandas as pd
import streamlit as st

from .aeg_dispatch import check_schedule, dispatch_assumption, source_limit_message
from .aeg_interconnection import run_interconnection
from .aeg_interconnection_drawing import delivery_chart, inspect_hour, state_details
from .aeg_interconnection_io import MAX_PROFILE_BYTES, demo_profile, read_profile_csv, report_csv, storage_requirement
from .aeg_workspace import Workspace


def _inputs(ws: Workspace) -> tuple[dict, dict] | None:
    inventory = ws.working_equipment()
    active = inventory[inventory.in_service]
    buses = active.loc[active.pp_table.eq("bus")].set_index("bus_id")
    if buses.empty:
        st.warning("Place a connection bus in service before starting a study.")
        return None
    loaded = active.loc[active.pp_table.eq("load"), "bus_id"].dropna()
    preferred = int(loaded.iloc[0]) if len(loaded) and loaded.iloc[0] in buses.index else int(buses.index[0])
    texas = ws.case.case_id == "activsg2000"
    if ws.case.case_id == "raw3" and 330 in buses.index:
        preferred = 330
    if texas and 2132 in buses.index:
        preferred = 2132
    select, load, pf = st.columns([2, 1, 1])
    bus_numbers = list(map(int, buses.index))
    bus_key = f"ix_bus_{ws.case.source_sha256}"
    if bus_key in st.session_state and st.session_state[bus_key] not in buses.index:
        st.session_state[bus_key] = preferred
    bus_id = select.selectbox("Point of interconnection", bus_numbers, index=bus_numbers.index(preferred),
                              format_func=lambda n: f"{n} · {buses.at[n, 'name']} · {buses.at[n, 'nominal_kv']:g} kV",
                              key=bus_key,
                              help="Apply the proposed constant-power load at this source bus.")
    default_peak = 0.4 if ws.case.case_id in {"cigre_mv", "mv_oberrhein"} else 24.0 if texas else 40.0
    peak = load.number_input("Proposed peak (MW)", min_value=0.001, value=default_peak, format="%.3f",
                             key=f"ix_peak_{ws.case.source_sha256}",
                             help="The hourly project fraction multiplies this MW request.")
    power_factor = pf.number_input("Lagging power factor", min_value=0.001, max_value=1.0,
                                   value=0.95, format="%.3f", step=0.01,
                                   help="The study derives positive reactive demand from each hour’s project MW.")
    dispatch = "fixed"
    if texas:
        labels = {"fixed": "Fixed generation", "headroom": "Share MW by headroom"}
        dispatch = st.radio("Generator dispatch", list(labels), format_func=labels.get, horizontal=True,
                            help="Applies to the GNN screen, AC verification, load relief and rating sensitivity.")
        st.caption(dispatch_assumption(dispatch))
        if dispatch == "headroom" and (ws.edits or ws.parameters):
            st.warning("Sharing MW requires the original Texas case. Select fixed generation to keep your edits.")
            return None
    modes = ["Texas project hour", "Synthetic Texas year", "Example profile", "Upload CSV"] if texas else ["Example profile", "Upload CSV"]
    mode = st.radio("Hourly profile", modes, horizontal=True)
    profile = demo_profile()
    source = {"name": "Built-in hourly example"}
    if mode == "Texas project hour":
        profile = [dict(hour=1, background_factor=1.0, project_fraction=1.0)]
        source = {"name": "Texas full-load project hour"}
    elif mode == "Synthetic Texas year":
        from .aeg_interconnection_io import texas_year_profile
        profile = texas_year_profile()
        source = {"name": "Synthetic Texas year"}
        st.caption("This synthetic annual demand profile is intended for a GNN voltage screen. "
                   "AC confirmation of every unique hour and selected outage can take substantially longer.")
    elif mode == "Upload CSV":
        uploaded = st.file_uploader("Hourly profile CSV", type="csv", key="ix_profile_file",
                                    help="Use consecutive one-hour intervals starting at 1. The background factor scales existing load. The project fraction specifies demand as a share of the proposed peak.")
        st.download_button("Download example profile", pd.DataFrame(profile).to_csv(index=False),
                           "hourly_profile.csv", "text/csv", key="ix_input_example")
        if uploaded is None:
            return None
        try:
            if not 0 < uploaded.size <= MAX_PROFILE_BYTES:
                raise ValueError("Choose a nonempty hourly profile CSV up to 2 MiB.")
            data = uploaded.getvalue()
            profile = read_profile_csv(data)
            source = {"name": uploaded.name, "sha256": sha256(data).hexdigest()}
        except ValueError as exc:
            st.error(str(exc))
            return None
    with st.expander(f"Hourly inputs · {len(profile):,} hours"):
        st.dataframe(pd.DataFrame(profile).rename(columns={"hour": "Hour", "background_factor": "Background load multiplier",
                                                          "project_fraction": "Fraction of project peak"}),
                     hide_index=True, use_container_width=True)
    branch_ids = ws.case.branches.branch_id[ws.case.branches.branch_id.isin(active.equipment_id)].tolist()
    labels = {item.branch_id: f"{item.branch_id} · {item.from_bus} → {item.to_bus}"
              for item in ws.case.branches.itertuples()}
    attached = {uid: name for name, uid in ws.contingency_set.definitions} if ws.contingency_set else {}
    labels.update({uid: f"{name} · {labels[uid]}" for uid, name in attached.items() if uid in labels})
    initial = [uid for uid in branch_ids if uid in attached]
    if texas and ws.contingency_set is None and "branch:1" in branch_ids:
        initial = ["branch:1"]
    outage_key = f"ix_outages_{ws.case.source_sha256}_{st.session_state.get('aeg_file_revision', 0)}"
    eligible = set(branch_ids)
    unavailable = [uid for uid in attached if uid not in eligible]
    if unavailable:
        st.warning("These attached outages are outside the eligible in-service circuits: " + ", ".join(unavailable))
    prior = st.session_state.get(outage_key, [])
    if any(uid not in eligible for uid in prior):
        st.session_state[outage_key] = [uid for uid in prior if uid in eligible]
    outages = st.multiselect("Independent circuit outages", branch_ids, default=initial, format_func=labels.get,
                             key=outage_key,
                             help="The intact network is always included. Each selection removes one circuit from the working network for the entire profile.")
    return dict(bus_id=bus_id, peak_mw=peak, power_factor=power_factor, profile=profile, outages=outages,
                dispatch=dispatch), source


def _signature(ws: Workspace, request: dict, source: dict) -> str:
    inputs = [ws.case.case_id, ws.case.source_sha256, ws.edits, ws.parameters, ws.names, asdict(ws.limits),
              st.session_state.get("aeg_file_revision", 0), request, source,
              ws.contingency_set.sha256 if ws.contingency_set else None]
    return sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _run_progress(function: Callable[..., dict], *args: Any, **kwargs: Any) -> dict:
    progress = st.progress(0.0, text="Starting AC studies…")
    last_update = 0.0
    def update(done: int, total: int, label: str) -> None:
        nonlocal last_update
        now = monotonic()
        if done == total or now - last_update >= 0.25:
            progress.progress(done / total, text=f"{done:,} / {total:,} · {label}")
            last_update = now
    try:
        return function(*args, **kwargs, progress=update)
    finally:
        progress.empty()


def _export(report: dict, case_id: str, *, prefix: str) -> None:
    cols = st.columns(2)
    cols[0].download_button("Download hourly states (CSV)", report_csv(report), f"{case_id}-{prefix}.csv", "text/csv",
                            key=f"ix_csv_{prefix}")
    cols[1].download_button("Download complete study (JSON)", json.dumps(report, allow_nan=False).encode(),
                            f"{case_id}-{prefix}.json", "application/json", key=f"ix_json_{prefix}")


def _alternatives(ws: Workspace, report: dict, signature: str) -> dict | None:
    from .aeg_interconnection_options import run_uprate, upratable_branches

    storage = storage_requirement(report)
    with st.expander("Battery support at the project bus"):
        st.caption(storage["reason"])
        if storage["energy_mwh"] is not None:
            cols = st.columns(3)
            for col, (label, field, unit) in zip(cols, [("Peak discharge", "peak_mw", "MW"),
                                                        ("Peak inverter capacity", "peak_mva", "MVA"),
                                                        ("Delivered AC energy", "energy_mwh", "MWh")]):
                col.metric(label, f"{storage[field]:.2f} {unit}")
    with st.expander("Circuit rating sensitivity"):
        choices = upratable_branches(ws)
        if not choices:
            st.caption("This case has no eligible positive MVA rating to adjust.")
            return
        st.caption("Study a higher circuit rating with the same impedance, controls and topology. The working case keeps its original rating.")
        preferred = next((row["peak_branch_id"] for row in report["rows"] if row["assessment"] == "Constrained"
                          and row["peak_branch_id"] in choices), choices[0])
        circ, change = st.columns(2)
        uid = circ.selectbox("Circuit to uprate", choices, index=choices.index(preferred))
        percent = change.number_input("Rating increase (%)", min_value=0.01, value=25.0, step=5.0)
        key = (signature, uid, percent)
        if st.button("Run rating sensitivity"):
            st.session_state.pop("aeg_interconnection_sensitivity", None)
            try:
                result = _run_progress(run_uprate, ws, report, uid, percent)
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                st.error(f"Rating sensitivity stopped. {exc}")
            else:
                for field in ("profile_source", "contingency_file"):
                    if field in report["metadata"]:
                        result["metadata"][field] = report["metadata"][field]
                st.session_state.aeg_interconnection_sensitivity = (key, result)
        saved = st.session_state.get("aeg_interconnection_sensitivity")
        if saved is not None and saved[0] == key:
            comparison = saved[1]
            for field, label in [("constrained_states", "Constrained states"), ("indeterminate_states", "Indeterminate states")]:
                st.write(f"{label} · {report['summary'][field]:,} original → {comparison['summary'][field]:,} uprated")
            _export(comparison, ws.case.case_id, prefix="rating-sensitivity")
            return comparison
    return None


def _costs(report: dict, upgraded: dict | None) -> None:
    with st.expander("Compare costs over the modeled hours"):
        from .aeg_interconnection_io import scenario_costs
        st.caption("Enter project-specific assumptions in USD. Blank values mean unknown. Installed costs are paid in full in this comparison.")
        left, right = st.columns(2)
        flex = left.number_input("Load curtailment (USD/MWh)", min_value=0.0, value=None)
        energy = right.number_input("Stored energy (USD/MWh delivered)", min_value=0.0, value=None)
        battery = left.number_input("Battery installed cost (USD)", min_value=0.0, value=None)
        wires = right.number_input("Circuit upgrade installed cost (USD)", min_value=0.0, value=None,
                                   disabled=upgraded is None, help="Run a circuit rating sensitivity to evaluate this option.")
        prices = dict(flex_usd_per_mwh=flex, stored_energy_usd_per_mwh=energy, storage_installed_usd=battery,
                      upgrade_installed_usd=wires if upgraded else None)
        priced = scenario_costs(report, **prices, upgrade_report=upgraded)
        st.dataframe(pd.DataFrame(priced).rename(columns={
            "option": "Option", "status": "Study status", "curtailed_mwh": "Curtailment (MWh)",
            "discharged_mwh": "Discharge (MWh)", "installed_usd": "Installed (USD)",
            "energy_or_flex_usd": "Energy or curtailment (USD)", "modeled_horizon_total_usd": "Modeled total (USD)"}),
            hide_index=True, use_container_width=True)
        if any(value is not None for value in prices.values()):
            details = dict(metadata=report["metadata"], price_assumptions=prices, options=priced,
                           rating_sensitivity=upgraded["metadata"]["rating_sensitivity"] if upgraded else None)
            st.download_button("Download cost assumptions and comparison", json.dumps(details, allow_nan=False),
                               f"{report['metadata']['case_id']}-comparison.json", "application/json", key="ix_costs_json")


def _gnn_check(ws: Workspace, report: dict, hour: int, outage: str | None, signature: str) -> None:
    if ws.case.case_id not in {"cigre_mv", "mv_oberrhein", "activsg2000"}:
        return
    transmission = ws.case.case_id == "activsg2000"
    selected_outage = outage if transmission else None
    with st.expander("Compare with the GNN"):
        from .aeg_interconnection_options import project_crosscheck
        from .gnn_device import available_devices
        devices = available_devices()
        device = st.selectbox("GNN inference device", list(devices), format_func=devices.get)
        target = "Feeder voltage and thermal loading"
        if transmission:
            target = "Voltage classification above 100 kV"
            if selected_outage is None:
                target += " · intact branch loading when the residual model applies"
        st.caption(f"{target} · hour {hour} · {selected_outage or 'intact network'}. The hourly schedule uses AC.")
        key = (signature, hour, device, selected_outage)
        if st.button("Cross-check GNN against AC"):
            st.session_state.pop("aeg_interconnection_gnn", None)
            try:
                with st.spinner("Computing GNN and AC equipment values…"):
                    value = project_crosscheck(ws, report, hour, device, outage=selected_outage)
                st.session_state.aeg_interconnection_gnn = (key, value)
            except (ValueError, OSError, ImportError, RuntimeError) as exc:
                st.error(f"Could not compare this operating point. {exc}")
        result = st.session_state.get("aeg_interconnection_gnn")
        if result is not None and result[0] == key:
            comparison = result[1]
            st.caption(comparison["assessment"])
            columns = {"unit": "Unit", "mae": "Mean absolute error", "assessed": "Assessed",
                       "violation_f1": "Violation F1", "detected": "Detected", "false_alerts": "False alerts",
                       "missed": "Missed violations", "in_range": "True negatives"}
            metrics = pd.DataFrame.from_dict(comparison["targets"], orient="index")
            st.dataframe(metrics.reindex(columns=list(columns)).rename(columns=columns), use_container_width=True)
            for name, reason in comparison.get("unavailable", {}).items():
                st.info(f"{name.capitalize()} GNN unavailable · {reason}")
            st.download_button("Download GNN comparison (JSON)", json.dumps(comparison, allow_nan=False),
                               f"{ws.case.case_id}-hour-{hour}-gnn.json", "application/json", key="ix_gnn_json")


def _verify_candidate(ws: Workspace, request: dict, signature: str, screen: dict, selected: list[int]) -> None:
    rows = screen["rows"]
    first = max(rows, key=lambda entry: (entry["alert_buses"], entry["highest_score"]))
    prefix = "ix_candidate_" + signature
    hour_key, outage_key = prefix + "_hour", prefix + "_outage"
    if selected and st.session_state.get(prefix+"_row") != selected[0]:
        choice = rows[selected[0]]
        st.session_state[hour_key] = choice["hour"]
        st.session_state[outage_key] = choice["outage"] or "Intact network"
        st.session_state[prefix+"_row"] = selected[0]
    st.markdown("**Verify a screened hour**")
    hcol, scol = st.columns(2)
    hour = hcol.number_input("Candidate hour", min_value=1, max_value=len(request["profile"]),
                             value=first["hour"], step=1, key=hour_key)
    states = ["Intact network", *request["outages"]]
    state = scol.selectbox("Candidate network state", states, index=states.index(first["outage"] or "Intact network"),
                           key=outage_key)
    outage = None if state == "Intact network" else state
    candidate = next(item for item in rows if item["hour"] == hour and item["outage"] == outage)
    ids = screen["alert_bus_sets"][candidate["alert_set"]]
    st.caption(f"Hour {hour} · {state} · {len(ids):,} bus alerts · highest score {candidate['highest_score']:.4f} at bus {candidate['highest_score_bus_id']}.")
    if ids:
        with st.expander("GNN-flagged source buses"):
            st.text(", ".join(map(str, ids)))
    key = (signature, screen["metadata"]["started_utc"], hour, outage)
    if st.button("Verify selected hour with AC"):
        st.session_state.pop("aeg_interconnection_candidate", None)
        entered = dict(request, profile=[dict(request["profile"][hour - 1], hour=1)], outages=[outage] if outage else [])
        try:
            result = _run_progress(run_interconnection, ws, **entered)
            state_row = next(r for r in result["rows"] if r["outage"] == outage)
            check_schedule(request["dispatch"], candidate.get("schedule_sha256"), state_row.get("project_dispatch"))
        except (ValueError, ArithmeticError, OSError, ImportError, RuntimeError) as exc:
            st.error(f"The selected hour could not be verified. {exc}")
            return
        result["metadata"]["gnn_candidate"] = dict(source_profile_hour=hour, selected_outage=outage,
                                                   dispatch=request["dispatch"], schedule_sha256=candidate.get("schedule_sha256"),
                                                   profile_hours=len(request["profile"]), selected_input=request["profile"][hour-1],
                                                   checkpoint_sha256=screen["metadata"]["checkpoint_sha256"],
                                                   screen_started_utc=screen["metadata"]["started_utc"],
                                                   cutoff=screen["metadata"]["cutoff"], alert_buses=ids)
        st.session_state.aeg_interconnection_candidate = (key, result)
    verified = st.session_state.get("aeg_interconnection_candidate")
    if verified is not None and verified[0] == key:
        report = verified[1]
        row = next(item for item in report["rows"] if item["outage"] == outage)
        state_details(ws, dict(row, hour=hour, gnn_alert_ids=ids), request, signature, key="ix_candidate")
        st.download_button("Download verified candidate (JSON)", json.dumps(report, allow_nan=False),
                           f"hour-{hour}-candidate.json", "application/json", key="ix_candidate_json")


def _sampled_voltage_check(ws: Workspace, screen: dict, signature: str) -> None:
    with st.expander("Verify a sample of screened hours with AC"):
        hours = screen["summary"]["hours"]
        hcol, scol = st.columns(2)
        sample_hours = hcol.number_input("Hours to verify", min_value=1, max_value=hours, value=min(12, hours))
        seed = scol.number_input("Sampling seed", min_value=0, value=2026, step=1)
        st.caption("The seed selects hours independently of GNN alerts. AC checks the intact network and every "
                   "screened outage at those hours. Voltage agreement uses only accepted AC results.")
        key = (signature, screen["metadata"]["started_utc"], sample_hours, seed)
        saved = st.session_state.get("aeg_interconnection_audit")
        if saved is not None and saved[0] != key:
            st.session_state.pop("aeg_interconnection_audit")
            saved = None
        if st.button("Verify sampled hours with AC"):
            st.session_state.pop("aeg_interconnection_audit", None)
            try:
                from .aeg_interconnection_audit import audit_voltage_timeline
                audit = _run_progress(audit_voltage_timeline, ws, screen, sample_hours=sample_hours, seed=seed)
            except (ValueError, ArithmeticError, OSError, ImportError, RuntimeError) as exc:
                st.error(f"Sample verification stopped. {exc}")
                return
            saved = st.session_state.aeg_interconnection_audit = (key, audit)
        if saved is None:
            return
        audit = saved[1]
        summary = audit["summary"]
        st.write(f"Sampled **{summary['sampled_hours']:,} of {hours:,} profile hours**. "
                 f"AC accepted {summary['accepted_states']:,} of {summary['attempted_states']:,} hour / network pairs "
                 f"and rejected {summary['rejected_states']:,}.")
        st.caption(f"All selected network states qualified in {summary['fully_accepted_hours']:,} sampled hours. "
                   f"The sample covers {summary['assessed_bus_states']:,} assessed bus observations. "
                   "Each alert or violation count uses one bus in one accepted hour and network state as its unit.")
        labels = {"outage": "Network state", "attempted_states": "Attempted states", "accepted_states": "Accepted states",
                  "rejected_states": "Rejected states", "detected": "Detected violations", "false_alerts": "False alerts",
                  "missed": "Missed violations", "in_range": "True negatives", "precision": "Precision",
                  "recall": "Recall", "violation_f1": "GNN violation F1", "prior_f1": "Intact-prior F1"}
        metrics = pd.DataFrame(audit["by_topology"])
        metrics["outage"] = metrics["outage"].fillna("Intact network")
        metrics["prior_f1"] = [row["intact_prior"]["violation_f1"] for row in audit["by_topology"]]
        st.dataframe(metrics[list(labels)].rename(columns=labels), hide_index=True, use_container_width=True)
        st.caption("The intact-prior baseline applies each network state's voltage limits to the intact base-case voltages.")
        _audit_states(audit)
        st.download_button("Download sample verification (JSON)", json.dumps(audit, allow_nan=False),
                           f"{ws.case.case_id}-{audit['metadata']['dispatch']}-voltage-sample.json",
                           "application/json", key="ix_audit_json")


def _audit_states(audit: dict) -> None:
    """Show solver status separately from eligibility, with reference injections and source IDs."""
    rejected = audit["summary"]["rejected_states"]
    if rejected:
        st.warning(f"{rejected:,} states were excluded from scoring. Check the solver and source limits below.")
    review = ["All sampled states", "Missed violations", "False alerts"]
    if rejected:
        review.insert(0, "Rejected states")
    selected = st.radio("Review sample", review, horizontal=True)
    rows = []
    for item in audit["rows"]:
        if ((selected == "Rejected states" and item["status"] != "rejected")
                or (selected == "Missed violations" and not item.get("missed"))
                or (selected == "False alerts" and not item.get("false_alerts"))):
            continue
        ref = next((r for r in item["reference_sources"] if r["in_service"]), {})
        row = {"Hour": item["hour"], "Network state": item["outage"] or "Intact network",
               "AC solve": item["ac_status"], "Scoring": item["status"], "Reason": item["reason"],
               "Reference": ref.get("equipment_id"), "Reference MW": ref.get("p_mw"),
               "Reference Mvar": ref.get("q_mvar")}
        if item["source_limit_violations"]:
            row["Reason"] = " ".join(source_limit_message(v) for v in item["source_limit_violations"])
        if item["dispatch_summary"]:
            row["Schedule change (MW)"] = item["dispatch_summary"]["change_mw"]
        for field, label in (("missed_bus_ids", "Missed bus IDs"), ("false_alert_bus_ids", "False alert bus IDs")):
            row[label] = ", ".join(map(str, item[field])) if field in item else None
        rows.append(row)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.caption("No sampled states match this filter.")


def _clear_screen() -> None:
    for name in ("timeline", "audit", "candidate", "candidate_snapshot"):
        st.session_state.pop(f"aeg_interconnection_{name}", None)


def _texas_voltage_screen(ws: Workspace, request: dict, signature: str) -> None:
    if ws.case.case_id != "activsg2000":
        _clear_screen()
        return
    with st.expander("Screen the hourly profile with the Texas voltage GNN"):
        from .gnn_device import available_devices
        devices = available_devices()
        device = st.selectbox("Profile screening device", list(devices), format_func=devices.get)
        st.caption("Score the original synthetic Texas network before running AC. A GNN alert identifies a candidate bus for verification.")
        key = (signature, device)
        if st.button("Run GNN voltage screen"):
            _clear_screen()
            try:
                from .aeg_interconnection_timeline import screen_voltage_timeline
                screening = _run_progress(screen_voltage_timeline, ws, **request, device=device)
                st.session_state.aeg_interconnection_timeline = (key, screening)
            except (ValueError, OSError, ImportError, RuntimeError) as exc:
                st.error(f"Profile screening stopped. {exc}")
        saved = st.session_state.get("aeg_interconnection_timeline")
        if saved is None or saved[0] != key:
            _clear_screen()
            return
        output = saved[1]
        summary = output["summary"]
        st.write(f"**{summary['states_with_alerts']:,} of {summary['scored_states']:,} hour / state pairs** "
                 f"have voltage alerts · {summary['model_graphs']:,} graphs scored on {summary['device']}")
        data = pd.DataFrame(output["rows"])
        data["outage"] = data.outage.fillna("Intact network")
        st.caption("Select a row to inspect its hour and network state, or use the candidate controls below.")
        selection = st.dataframe(data[["hour", "outage", "requested_mw", "alert_buses", "highest_score", "highest_score_bus_id"]].rename(columns={
            "hour": "Hour", "outage": "Network state", "requested_mw": "Requested (MW)", "alert_buses": "Bus alerts",
            "highest_score": "Highest alert score", "highest_score_bus_id": "Bus with highest score"}),
            hide_index=True, use_container_width=True, selection_mode="single-row", on_select="rerun",
            key="ix_candidates_"+signature)
        st.download_button("Download GNN profile screen (JSON)", json.dumps(output, allow_nan=False),
                           f"{ws.case.case_id}-gnn-profile.json", "application/json", key="ix_gnn_profile_json")
    _sampled_voltage_check(ws, output, signature)
    _verify_candidate(ws, request, signature, output, selection.selection.rows)


def interconnection_view(ws: Workspace) -> None:
    """Compare additional load, flexibility and circuit ratings over a profile and selected outages."""
    st.subheader("Large-load interconnection",
                 help="Compare the working case and a proposed load at the same hour and outage. Review the binding equipment and AC-verified load relief.")
    st.caption(f"{ws.case.name} · Hourly AC power flow · pandapower on CPU")
    inputs = _inputs(ws)
    if inputs is None:
        st.session_state.pop("aeg_interconnection_result", None)
        _clear_screen()
        return
    request, source = inputs
    signature = _signature(ws, request, source)
    saved = st.session_state.get("aeg_interconnection_result")
    if saved is not None and saved[0] != signature:
        st.session_state.pop("aeg_interconnection_result", None)
        saved = None
    hours, states = len(request["profile"]), 1 + len(request["outages"])
    st.caption(f"{hours:,} hours × {states:,} network states · {hours * states:,} paired comparisons. "
               "Each pair uses the same background load and outage, with and without the project.")
    if hours * states >= 100:
        st.info(f"The requested profile contains {2 * hours * states:,} baseline and project evaluations before relief checks. "
                "Repeated operating points can reuse results. This CPU study runs in the current session.")
    _texas_voltage_screen(ws, request, signature)
    if st.button("Run interconnection study", type="primary", icon=":material/play_arrow:"):
        for name in ("result", "snapshot", "sensitivity", "gnn"):
            st.session_state.pop(f"aeg_interconnection_{name}", None)
        try:
            report = _run_progress(run_interconnection, ws, **request)
        except (ValueError, ArithmeticError, OSError, ImportError, RuntimeError) as exc:
            st.error(f"Interconnection study stopped. {exc}")
            return
        report["metadata"]["profile_source"] = source
        if ws.contingency_set:
            report["metadata"]["contingency_file"] = {
                "filename": ws.contingency_set.filename, "sha256": ws.contingency_set.sha256,
                "selected_definitions": [{"name": name, "outage": uid} for name, uid in ws.contingency_set.definitions
                                         if uid in request["outages"]]}
        saved = (signature, report)
        st.session_state.aeg_interconnection_result = saved
    if saved is None:
        return
    report = saved[1]
    st.subheader("Hourly delivery")
    delivery_chart(report)
    st.subheader("Network inspection")
    hour, outage = inspect_hour(ws, report, request, signature)
    upgraded = _alternatives(ws, report, signature)
    _costs(report, upgraded)
    _gnn_check(ws, report, hour, outage, signature)
    _export(report, ws.case.case_id, prefix="interconnection")
