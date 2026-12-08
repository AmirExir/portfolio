"""AC-verified hourly delivery chart, binding equipment and source-keyed network drawing."""
from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .aeg_interconnection import solve_interconnection_snapshot
from .aeg_workspace import Workspace
from .network_drawing import AC_BUS_COLORS, network_figure
from .one_line_meters import MeterLayers


def _atlas_violations(fig: go.Figure, buses: pd.DataFrame, branches: pd.DataFrame) -> None:
    """Bring AC voltage violations and the most heavily overloaded circuits above the dense base-map traces."""
    for status, color in (("High", "#bd243e"), ("Low", "#115bc4")):
        flagged = buses[buses["AC status"].eq(status)]
        if not flagged.empty:
            fig.add_trace(go.Scattermapbox(lon=flagged.lon, lat=flagged.lat, mode="markers", showlegend=False,
                                          marker={"color": color, "size": 10}, customdata=flagged.bus_id,
                                          text=flagged["AC voltage (pu)"], name=f"{status} voltage",
                                          hovertemplate="Bus %{customdata} · %{text:.4f} pu<extra></extra>"))
    ranks = branches[branches["AC thermal status"].eq("Overloaded")]
    if ranks.empty:
        return
    ranks = ranks.nlargest(6, "AC loading (%)")
    nodes = buses.set_index("bus_id")
    points = []
    for row in ranks.itertuples():
        route = row.route_lonlat
        if isinstance(route, (tuple, list, np.ndarray)) and len(route) >= 2:
            path = np.asarray(route, dtype=float)
        else:
            path = nodes.loc[[row.from_bus, row.to_bus], ["lon", "lat"]].to_numpy()
        distance = np.r_[0., np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        points.append([np.interp(distance[-1] / 2, distance, axis) for axis in path.T])
    x, y = zip(*points)
    fig.add_trace(go.Scattermapbox(lon=x, lat=y, mode="markers", name="Highest overloads",
                                  marker={"color": "#e47111", "size": 13}, customdata=ranks.branch_id,
                                  text=ranks["AC loading (%)"],
                                  hovertemplate="%{customdata} · %{text:.1f}% loading<extra></extra>"))


def _fit_atlas(fig: go.Figure, buses: pd.DataFrame) -> None:
    # MapLibre uses a 512-pixel Mercator world at zoom zero. Fit the usable height and a phone-width map.
    x = np.deg2rad(buses.lon.to_numpy())
    y = np.arcsinh(np.tan(np.deg2rad(np.clip(buses.lat.to_numpy(), -85, 85))))
    scale = min(355 / max(np.ptp(x), 1e-8), 370 / max(np.ptp(y), 1e-8))
    center = dict(lon=np.rad2deg((x.min() + x.max()) / 2),
                  lat=np.rad2deg(np.arctan(np.sinh((y.min() + y.max()) / 2))))
    fig.update_layout(height=520, mapbox_center=center, mapbox_zoom=np.clip(np.log2(2*np.pi*scale / 512), 0, 15))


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
                                                  background_factor=row["background_factor"], outage=row["outage"])
        st.session_state[cache] = (snap_key, snap)
    else:
        snap = saved[1]
    # Diagram uses the ordinary result-to-equipment joins while preserving the active base and its AC results.
    drawing = copy(ws)
    drawing.reports = {"Selected hour": snap}
    drawing.selected_report = "Selected hour"
    bus_id = request["bus_id"]
    buses, branches = drawing.diagram(bus_ids=frozenset(ws.case.buses.bus_id))
    geographic = False
    if buses[["lon", "lat"]].notna().all().all():
        geographic = st.radio("Planning map", ["Geographic atlas", "One-line"], horizontal=True, key=key+"_geo") == "Geographic atlas"
    meter_options, flow_options = st.columns(2)
    labels = meter_options.checkbox("Show voltage and loading labels", value=len(buses) <= 64, key=key+"_labels",
                         help="Display solved bus voltage as a percentage of nominal and circuit loading as a percentage of its applied rating.")
    flows = flow_options.checkbox("Show terminal MW and Mvar", key=key+"_flows", help="Label the signed power entering each circuit at its source from-bus terminal.")
    equipment = ws.working_equipment()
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
                         equipment=equipment, meters=MeterLayers(voltage=labels, thermal=labels, mw=flows, mvar=flows))
    fig.update_traces(name="Project bus", selector={"name": "Focus bus"})
    if geographic and len(buses) > 100:
        _fit_atlas(fig, buses)
        _atlas_violations(fig, buses, branches)
    if len(buses) > 100:
        point = buses.loc[buses.bus_id.eq(bus_id)].iloc[0]
        trace = go.Scattermapbox if geographic else go.Scatter
        location = {"lon": [point.lon], "lat": [point.lat]} if geographic else {"x": [point.x], "y": [point.y]}
        if load_choice == "Requested load" and row.get("gnn_alert_ids"):
            flagged = buses[buses.bus_id.isin(row["gnn_alert_ids"])]
            locations = dict(lon=flagged.lon, lat=flagged.lat) if geographic else dict(x=flagged.x, y=flagged.y)
            fig.add_trace(trace(**locations, mode="markers", name="GNN voltage alert", marker={"size": 16, "color": "#733b94"},
                                customdata=flagged.bus_id,
                                hovertemplate="GNN voltage alert · bus %{customdata}<extra></extra>"))
            fig.add_trace(trace(**locations, mode="markers", showlegend=False, name="AC at GNN alert",
                                marker={"size": 8, "color": flagged["AC status"].map(AC_BUS_COLORS).fillna("#888888")},
                                customdata=flagged.bus_id, text=flagged["AC voltage (pu)"],
                                hovertemplate="GNN-flagged bus %{customdata} · AC %{text:.4f} pu<extra></extra>"))
        fig.add_trace(trace(**location, mode="markers+text", name="Project bus",
                            marker={"size": 14, "color": "#183499"}, text=[f"POI {bus_id}"],
                            textposition="top center", hovertemplate=f"Project at bus {bus_id}<extra></extra>"))
    st.plotly_chart(fig, use_container_width=True, key=key+"_network")
    st.caption(f"Hour {row['hour']} · {row['outage'] or 'Intact network'} · {load_mw:g} MW project at bus {bus_id} · "
               f"{snap['status']} · Blue = low voltage, red = high voltage, orange = thermal overload.")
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
