"""AC-verified hourly delivery chart, binding equipment and source-keyed network drawing."""
from __future__ import annotations

from copy import copy

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .aeg_dispatch import source_limit_message
from .aeg_interconnection import solve_interconnection_snapshot
from .aeg_workspace import Workspace
from .grid_atlas_style import PUBLIC_ATLAS_URL
from .network_drawing import network_figure
from .one_line_meters import MeterLayers


def delivery_chart(report: dict) -> None:
    """Plot the AC-verified common delivery schedule for the selected contingencies."""
    summary = report["summary"]
    cols = st.columns(4)
    for col, (label, field) in zip(cols, [("Hour / state pairs", "evaluated_states"), ("Clear", "clear_states"),
                                         ("Constrained", "constrained_states"), ("Indeterminate", "indeterminate_states")]):
        col.metric(label, f"{summary[field]:,}")
    frame = pd.DataFrame(report["schedule"])
    fig = go.Figure()
    for field, label, color in [("requested_mw", "Project request", "#5384bc"),
                                ("verified_served_mw", "AC-verified across selected states", "#228f76")]:
        fig.add_scatter(x=frame.hour, y=frame[field], name=label, mode="lines+markers",
                        connectgaps=False, line={"color": color},
                        hovertemplate=f"Hour %{{x}} · {label} %{{y:.2f}} MW<extra></extra>")
    fig.update_layout(height=255, margin=dict(l=0, r=0, t=8, b=0), hovermode="x unified",
                      xaxis_title="Study hour", yaxis_title="Project load (MW)",
                      legend=dict(orientation="h", y=1.03, yanchor="bottom"))
    st.plotly_chart(fig, use_container_width=True, key="ix_timeline")
    fractions = ", ".join(f"{100 * f:g}%" for f in sorted(report["metadata"]["served_fractions"]))
    st.caption(f"Tested shares of the hourly request were {fractions}. The verified curve shows the largest tested MW "
               "that cleared every selected network state. A gap means no common level was verified.")
    with st.expander("Hourly curtailment schedule"):
        st.dataframe(frame.rename(columns={"hour": "Hour", "requested_mw": "Requested (MW)",
                                          "verified_served_mw": "AC-verified served (MW)",
                                          "curtailment_mw": "Curtailment (MW)", "status": "Schedule status"}),
                     hide_index=True, use_container_width=True)


def _generator_readings(equipment: pd.DataFrame, snap: dict) -> None:
    """Show original setpoints, solved injections and source bounds for the selected state."""
    if summary := snap.get("dispatch_summary"):
        st.caption(f"Scheduled generation change from base · {summary['change_mw']:+,.3f} MW "
                   f"across {summary['changed_units']:,} units. The reference balances residual losses.")
    if violations := snap["source_limit_violations"]:
        st.warning(" ".join(source_limit_message(v) for v in violations[:2]))
    generators = equipment.pp_table.isin(["gen", "sgen", "ext_grid"])
    if not generators.any():
        return
    for key in ("p_mw", "q_mvar"):
        solved = {uid: pair[key] for uid, pair in snap["generator_injections"].items()}
        equipment["solved_" + key] = equipment.equipment_id.map(solved)
    with st.expander("Generator outputs and capability limits"):
        labels = {"equipment_id": "Source ID", "bus_id": "Bus", "kind": "Device", "in_service": "In service",
                  "p_mw": "Base setpoint (MW)", "solved_p_mw": "AC (MW)", "min_p_mw": "Min (MW)",
                  "max_p_mw": "Max (MW)", "solved_q_mvar": "AC (Mvar)", "min_q_mvar": "Min (Mvar)",
                  "max_q_mvar": "Max (Mvar)"}
        data = equipment.loc[generators].reindex(columns=list(labels))
        st.dataframe(data.rename(columns=labels), hide_index=True, use_container_width=True)
        st.caption("Positive injections supply the bus. Blank readings or limits are unavailable.")


def _snapshot_view(ws: Workspace, row: dict, request: dict, signature: str, key: str) -> None:
    load_levels = {"Requested load": row["requested_mw"], "Without project": 0.0}
    if row["verified_served_mw"] is not None and row["verified_served_mw"] not in load_levels.values():
        load_levels["Verified for this state"] = row["verified_served_mw"]
    load_choice = st.radio("Network loading", list(load_levels), horizontal=True, key=key + "_network_loading")
    load_mw = load_levels[load_choice]
    snap_key = (signature, row["hour"], row["outage"], load_mw)
    cache = "aeg_interconnection_snapshot" if key == "ix" else "aeg_interconnection_candidate_snapshot"
    saved = st.session_state.get(cache)
    if saved is None or saved[0] != snap_key:
        with st.spinner("Solving the selected network for the drawing…"):
            snap = solve_interconnection_snapshot(ws, bus_id=request["bus_id"], requested_mw=load_mw,
                                                  power_factor=request["power_factor"],
                                                  dispatch=request.get("dispatch", "fixed"),
                                                  background_factor=row["background_factor"], outage=row["outage"])
        st.session_state[cache] = (snap_key, snap)
    else:
        snap = saved[1]
    # Diagram uses the ordinary result-to-equipment joins while preserving the active base and its AC results.
    drawing = copy(ws)
    drawing.reports = {"Selected hour": snap}
    drawing.selected_report = "Selected hour"
    bus_id = request["bus_id"]
    has_geo = ws.case.buses[["lon", "lat"]].notna().all().all()
    geographic = False
    if has_geo:
        geographic = st.radio("Planning map", ["Geographic atlas", "One-line"],
                              horizontal=True, key=key + "_geo") == "Geographic atlas"
    if len(ws.case.buses) > 100:
        extent = st.radio("Drawing extent", ["Whole case", "Project bus and its circuits"],
                          horizontal=True, key=key + "_extent")
    else:
        extent = "Whole case"
    if extent == "Project bus and its circuits":
        buses, branches = drawing.bus_diagram(bus_id)
    else:
        buses, branches = drawing.diagram(bus_ids=frozenset(ws.case.buses.bus_id))
    if load_choice == "Requested load" and row.get("gnn_alert_ids"):
        buses["GNN alert"] = buses.bus_id.isin(row["gnn_alert_ids"])
    meter_options, flow_options = st.columns(2)
    labels = meter_options.checkbox("Show voltage and loading labels", value=len(buses) <= 64, key=key+"_labels",
                         help="Display solved bus voltage as a percentage of nominal and circuit loading as a percentage of its applied rating.")
    flows = flow_options.checkbox("Show terminal MW and Mvar", key=key+"_flows", help="Label the signed power entering each circuit at its source from-bus terminal.")
    equipment = ws.working_equipment()
    _generator_readings(equipment, snap)
    if not geographic and len(buses) <= 80:
        # Source load setpoints belong to the unscaled case. Show the hour's inputs for the drawing.
        loads = equipment.pp_table.eq("load")
        for field in ("p_mw", "q_mvar"):
            if field in equipment:
                equipment.loc[loads, field] *= row["background_factor"]
        if load_mw:
            requested = row["requested_mw"]
            project_q = row["requested_mvar"] * load_mw / requested
            project = dict(equipment_id="Interconnection project", pp_table="load", bus_id=bus_id,
                           kind="Proposed load", in_service=True, p_mw=load_mw, q_mvar=project_q)
            equipment = pd.concat([equipment, pd.DataFrame([project])], ignore_index=True)
    fig = network_figure(buses, branches, center_bus=bus_id, focused_branch=None,
                         geographic=geographic, labels=labels and len(buses) <= 100,
                         equipment=equipment, meters=MeterLayers(voltage=labels, thermal=labels, mw=flows, mvar=flows),
                         project_bus=True)
    st.plotly_chart(fig, use_container_width=True, key=key + "_network", config={"scrollZoom": True, "displaylogo": False})
    st.caption(f"Hour {row['hour']} · {row['outage'] or 'Intact network'} · {load_mw:g} MW project at bus {bus_id} · "
               f"{snap['status']} · {len(buses):,} buses and {len(branches):,} circuits in view.")
    if geographic:
        st.caption(f"Mapped equipment comes from {ws.case.name}. For public infrastructure, open the "
                   f"[North American Public Grid Atlas]({PUBLIC_ATLAS_URL}).")
    for issue in snap["diagnostics"]:
        st.caption(issue)


def inspect_hour(ws: Workspace, report: dict, request: dict, signature: str) -> tuple[int, str | None]:
    """Select a solved hourly state and inspect its constraints and exact network drawing."""
    rows = report["rows"]
    first = max(rows, key=lambda r: (r["assessment"] == "Constrained", r["assessment"] == "Indeterminate",
                                     r["curtailment_mw"] if r["curtailment_mw"] is not None else -1,
                                     r["peak_loading_percent"] or 0))
    choose_hour, choose_state = st.columns(2)
    hour = choose_hour.number_input("Study hour", min_value=1, max_value=report["summary"]["hours"],
                                    value=first["hour"], key=f"ix_hour_{signature}", step=1)
    candidates = [row for row in rows if row["hour"] == hour]
    options = [row["outage"] for row in candidates]
    outage = choose_state.selectbox("Network state", options, format_func=lambda uid: uid or "Intact network",
                                    index=options.index(first["outage"]), key=f"ix_state_{signature}")
    row = next(item for item in candidates if item["outage"] == outage)
    state_details(ws, row, request, signature, key="ix")
    return hour, outage


def state_details(ws: Workspace, row: dict, request: dict, signature: str, *, key: str) -> None:
    """Display matched background and added-load values for this source hour and network state."""
    st.write(f"**{row['assessment']}** with the project · **{row['baseline_assessment']}** before the project · "
             f"{row['requested_mw']:.2f} MW / {row['requested_mvar']:.2f} Mvar added")
    cols = st.columns(3)
    for col, label, field, unit, place in zip(cols, ("Peak loading", "Minimum voltage", "Maximum voltage"),
                                               ("peak_loading_percent", "min_vm_pu", "max_vm_pu"), ("%", "pu", "pu"),
                                               ("peak_branch_id", "min_bus_id", "max_bus_id")):
        value = row[field]
        col.metric(label, "—" if value is None else f"{value:.3f} {unit}")
        if row[place] is not None:
            col.caption(str(row[place]) if place == "peak_branch_id" else f"Bus {row[place]}")
    if row["constraints"]:
        st.dataframe(pd.DataFrame(row["constraints"])[["equipment_id", "kind", "unit", "limit",
                                                      "baseline_value", "project_value", "change"]].rename(columns={
            "equipment_id": "Equipment ID", "kind": "Constraint", "unit": "Unit", "limit": "Limit",
            "baseline_value": "Without project", "project_value": "With project", "change": "Impact"}),
            hide_index=True, use_container_width=True)
    if row["diagnostics"] or row["baseline_diagnostics"]:
        with st.expander("Hourly solve diagnostics"):
            for context, field in [("Without project", "baseline_diagnostics"), ("With project", "diagnostics")]:
                for item in row[field]:
                    st.caption(f"{context} · {item}")
    _snapshot_view(ws, row, request, signature, key)
