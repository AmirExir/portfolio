"""License-free EMT netlist workspace and waveform viewer."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .aeg_rlc import DEMO, MAX_BYTES, demo_reference, read_netlist, run_transient


def _waveforms(frame: pd.DataFrame, meta: dict, scope: str) -> None:
    """Display selected instantaneous signals on shared time and separate engineering axes."""
    voltages = [col for col in frame if col.startswith("V(")]
    currents = [col for col in frame if col.startswith("I(")]
    default_current = next((col for col in currents if col.upper().startswith("I(L")), currents[0])
    selection = st.columns(2)
    selected_v = selection[0].multiselect("Node voltages (V)", voltages, default=voltages[-1:],
                                          key=scope+"_v", max_selections=6)
    selected_i = selection[1].multiselect("Branch currents (A)", currents, default=[default_current],
                                          key=scope+"_i", max_selections=6)
    if selected_v or selected_i:
        rows = [group for group in (selected_v, selected_i) if group]
        fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.09)
        for i, group in enumerate(rows, 1):
            for name in group:
                fig.add_trace(go.Scatter(x=frame.time_s * 1000, y=frame[name], name=name, mode="lines",
                                         line=dict(width=1.6)), row=i, col=1)
            fig.update_yaxes(title_text="Voltage (V)" if group == selected_v else "Current (A)", row=i, col=1)
        fig.update_xaxes(title_text="Time (ms)", row=len(rows), col=1)
        fig.update_layout(height=370 if len(rows) == 2 else 260, margin=dict(t=10,l=10,r=12,b=10),
                          legend=dict(orientation="h", y=-0.18), hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True, key=scope+"_scope")
    stats = st.columns(3)
    if selected_v:
        stats[0].metric("Peak |V| · " + selected_v[0], f"{np.abs(frame[selected_v[0]]).max():,.4g} V")
    if selected_i:
        stats[1].metric("Peak |I| · " + selected_i[0], f"{np.abs(frame[selected_i[0]]).max():,.4g} A")
    stats[2].metric("Largest output step", f"{1e6*meta['actual_max_step_s']:g} µs")
    st.caption(f"{meta['samples']:,} samples · node 0 voltage reference · positive current enters each element at its first terminal.")


def show_free_emt(source: tuple[str, bytes] | None = None) -> None:
    """Run and inspect a passive RLC transient using a demonstration, upload, or active .cir document."""
    st.subheader("Linear circuit EMT")
    st.caption("Instantaneous resistor, inductor and capacitor waveforms · SciPy sparse LU · CPU")
    example = DEMO.read_bytes()
    if source is None:
        choice = st.radio("Circuit source", ["Series RLC energization", "Upload circuit netlist"],
                          horizontal=True, key="aeg_emt_netlist_source")
        if choice == "Upload circuit netlist":
            upload = st.file_uploader("SPICE circuit netlist", type=["cir", "net"], key="aeg_emt_netlist_upload")
            if upload is None:
                st.caption("Select a UTF-8 .cir or .net file, or download the example.")
                st.download_button("Example circuit netlist", example, DEMO.name, "text/plain")
                return
            if upload.size > MAX_BYTES:
                st.error("Choose a circuit netlist up to 128 KiB.")
                return
            source = (upload.name, upload.getvalue())
        else:
            source = (DEMO.name, example)
    filename, data = source
    try:
        circuit = read_netlist(data)
    except ValueError as exc:
        st.error(str(exc))
        return
    scope = "aeg_emt_rlc_" + circuit.digest
    st.write(circuit.title)
    st.caption(f"{Path(filename).name} · {len(circuit.nodes)} nodes plus ground · {len(circuit.elements)} elements · "
               f"{1e3*circuit.duration_s:g} ms duration")
    with st.expander("Circuit netlist and model scope"):
        st.code(data.decode("utf-8-sig"), language=None)
        st.download_button("Download circuit netlist", data, file_name=Path(filename).name, mime="text/plain",
                           key=scope+"_input")
        st.caption("Elements use ohms, henries and farads. Sources specify DC, piecewise-linear or sinusoidal "
                   "volts and amperes. Initialization solves the circuit's DC operating point. Native PSCAD component "
                   "libraries and control code require their native runner or a separately modeled equivalent circuit.")
    if st.button("Run free EMT", type="primary", key=scope+"_run"):
        st.session_state.pop("aeg_emt_rlc_result", None)
        try:
            with st.spinner("Solving both transient grids…"):
                meta, frame = run_transient(circuit)
                if circuit.digest == sha256(example).hexdigest():
                    meta["analytic_reference"] = demo_reference(frame)
                meta["source_filename"] = Path(filename).name
                st.session_state.aeg_emt_rlc_result = (circuit.digest, meta, frame)
        except ValueError as exc:
            st.error(str(exc))
            return
    last = st.session_state.get("aeg_emt_rlc_result")
    if last is None or last[0] != circuit.digest:
        return
    _, meta, frame = last
    for warning in meta["warnings"]:
        st.warning(warning)
    _waveforms(frame, meta, scope)
    st.caption(f"Halving the step changed sampled voltages by up to {meta['max_timestep_difference_v']:.4g} V "
               f"and currents by {meta['max_timestep_difference_a']:.4g} A. The plots use the finer grid.")
    if "analytic_reference" in meta:
        ref = meta["analytic_reference"]
        st.write(f"**Closed-form series RLC check** · maximum sampled error {ref['max_voltage_error_v']:.4g} V "
                 f"at the capacitor and {ref['max_current_error_a']:.4g} A through the inductor.")
    with st.expander("Numerical checks and source provenance"):
        st.json(meta)
    cols = st.columns(2)
    stem = Path(filename).stem
    cols[0].download_button("Download EMT waveforms (CSV)", frame.to_csv(index=False),
                            file_name=stem+"-waveforms.csv", mime="text/csv", key=scope+"_csv")
    cols[1].download_button("Download EMT run report (JSON)", json.dumps(meta, allow_nan=False, indent=2),
                            file_name=stem+"-run.json", mime="application/json", key=scope+"_json")
