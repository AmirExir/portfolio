"""Controls and applied measurement bases for the AEGLab study drawing."""
from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from .aeg_workspace import Workspace
from .one_line_meters import MeterLayers


def meter_controls(bus_count: int, *, gnn_target: str | None = None) -> MeterLayers:
    """Keep independent drawing layers across case edits and workspace tabs."""
    defaults = asdict(MeterLayers(thermal=bus_count <= 100, voltage=bus_count <= 100))
    saved = {**defaults, **st.session_state.get("aeg_meter_preferences", {})}
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="aeg_meter_controls"):
        st.markdown("**Meter layers**", width="content")
        mw = st.toggle("MW", value=saved["mw"], key="aeg_meter_mw", help="Signed active power at the selected circuit terminal.")
        mvar = st.toggle("Mvar", value=saved["mvar"], key="aeg_meter_mvar", help="Signed reactive power at the selected circuit terminal.")
        thermal = st.toggle("Thermal %", value=saved["thermal"], key="aeg_meter_thermal", help="Calculated loading as a percentage of the applied circuit rating.")
        voltage = st.toggle("Voltage %", value=saved["voltage"], key="aeg_meter_voltage", help="Solved voltage magnitude as a percentage of nominal bus voltage.")
        angle = st.toggle("Angle °", value=saved["angle"], key="aeg_meter_angle", help="Solved bus voltage phase angle in degrees relative to the island reference.")
        devices = st.toggle("Device P/Q", value=saved["devices"], key="aeg_meter_devices",
                            help="Solved generator, reference, load and shunt MW and Mvar. Positive values inject into the bus.")
        gnn = False
        if gnn_target:
            gnn_key = f"aeg_meter_gnn_{gnn_target}"
            if gnn_key not in st.session_state:
                st.session_state[gnn_key] = True
            gnn = st.toggle("GNN labels", key=gnn_key,
                            help="Predictions from the last GNN run on this exact working base case and dispatch.")
        terminal = saved["terminal"]
        if mw or mvar:
            options = ["From bus", "To bus", "Both ends"]
            terminal = st.selectbox("Flow terminal", options, index=options.index(terminal), key="aeg_meter_terminal",
                                    label_visibility="collapsed", width=140)
    layers = MeterLayers(mw, mvar, thermal, voltage, terminal, devices, angle, gnn)
    st.session_state.aeg_meter_preferences = asdict(layers)
    return layers


def meter_caption(ws: Workspace, branches: pd.DataFrame, layers: MeterLayers) -> str:
    """Identify the selected solve and coverage of the readings actually in view."""
    if not ws.report:
        return "Run AC power flow to calculate the AC readings."
    statements = [f"{ws.selected_report} · {ws.report['status']}."]
    if layers.mw or layers.mvar:
        statements.append("Positive MW and Mvar enter the circuit at the labeled bus.")
    if layers.thermal and len(branches):
        count = int(branches["AC loading (%)"].notna().sum()) if "AC loading (%)" in branches else 0
        rating = "emergency" if ws.report["outage"] and ws.limits.post_rating == "emergency" else "continuous"
        statements.append(f"Thermal loading uses the {rating} rating ({count:,}/{len(branches):,} circuits measured).")
    if layers.voltage:
        statements.append("Voltage is percent of nominal.")
    if layers.devices:
        statements.append("Positive device MW and Mvar inject into the bus. Negative values are demand.")
    return " ".join(statements)
