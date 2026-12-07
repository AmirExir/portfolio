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

from .aeg_rlc import Circuit, DEMO, MAX_BYTES, demo_reference, read_netlist, run_transient, source_pulse


def circuit_topology(circuit: Circuit) -> str:
    """Draw the actual netlist nodes, two-terminal devices and terminal order on a shared reference."""
    quote = json.dumps
    lines = ['digraph circuit {', 'graph [rankdir=LR, bgcolor="transparent", pad="0.18", nodesep="0.35", ranksep="0.48"];',
             'node [fontname="Helvetica", fontsize=12];', 'edge [color="#526d78", penwidth=1.3, arrowhead=none];']
    labels = {"R": "Resistor", "L": "Inductor", "C": "Capacitor", "V": "Voltage source", "I": "Current source"}
    units = {"R": "Ω", "L": "H", "C": "F"}
    for node in ("0", *circuit.nodes):
        label = "0 · ground" if node == "0" else node
        lines.append(f'{quote("node:"+node)} [shape=ellipse, style=filled, fillcolor="#e0f2ee", color="#599a8f", fontcolor="#15382f", label={quote(label, ensure_ascii=False)}];')
    for element in circuit.elements:
        reading = (f"{element.values[0]:g} {units[element.kind]}" if element.kind in units
                   else element.waveform.upper())
        label = quote(f"{element.name}\n{labels[element.kind]} · {reading}", ensure_ascii=False)
        part = quote("part:"+element.name)
        lines.append(f'{part} [shape=box, style="rounded,filled", fillcolor="#f0f4fa", color="#748a9c", fontcolor="#1c3046", label={label}];')
        lines.append(f'{quote("node:"+element.positive)} -> {part} [headlabel="+", fontcolor="#456981"];')
        lines.append(f'{part} -> {quote("node:"+element.negative)} [taillabel="−", fontcolor="#456981"];')
    return "\n".join([*lines, "}"])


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
    source_name = Path(filename).name
    original_hash = circuit.digest
    source_key = "aeg_emt_source_" + original_hash
    st.markdown(f"**{circuit.title}**")
    st.caption(f"{source_name} · {len(circuit.nodes)} nodes plus ground · {len(circuit.elements)} elements · "
               f"{1e3*circuit.duration_s:g} ms duration")
    event = None
    sources = {part.name: part for part in circuit.elements if part.waveform in {"pwl", "dc"}}
    choices = ["As specified in netlist", "Timed source pulse"] if sources else ["As specified in netlist"]
    mode = st.radio("EMT disturbance", choices, horizontal=True, key=source_key+"_mode",
                    help="A source pulse adds a finite-rise disturbance to an independent voltage or current source.")
    if mode == "Timed source pulse":
        selection = st.columns(2)
        source_id = selection[0].selectbox("Disturbed source", list(sources), key=source_key+"_device")
        unit = "V" if sources[source_id].kind == "V" else "A"
        offset = selection[1].number_input(f"Pulse offset ({unit})", value=-1., key=source_key+"_offset_"+unit,
                                           help="Signed amount added to the original waveform during the pulse.")
        duration_ms = 1e3*circuit.duration_s
        cols = st.columns(3)
        start_ms = cols[0].number_input("Pulse begins (ms)", value=duration_ms*0.3, format="%.6g", key=source_key+"_start")
        clear_ms = cols[1].number_input("Return begins (ms)", value=duration_ms*0.7, format="%.6g", key=source_key+"_clear")
        ramp_ms = cols[2].number_input("Edge duration (ms)", value=duration_ms*0.05, format="%.6g", key=source_key+"_edge")
        try:
            data = source_pulse(data, source_id, start_ms/1e3, clear_ms/1e3, ramp_ms/1e3, offset)
            circuit = read_netlist(data)
        except ValueError as exc:
            st.error(str(exc))
            return
        event = {"type": "additive finite-edge pulse", "source": source_id, "unit": unit, "offset": offset,
                 "start_s": start_ms/1e3, "return_s": clear_ms/1e3, "edge_duration_s": ramp_ms/1e3}
        st.download_button("Download disturbed netlist", data, file_name=Path(source_name).stem+"-pulse.cir",
                           mime="text/plain", key=source_key+"_derived")
    identity = (circuit.digest, source_name, original_hash)
    scope = "aeg_emt_rlc_" + sha256(repr(identity).encode()).hexdigest()
    if st.button("Run free EMT", type="primary", key=scope+"_run",
                 help="Simulate the selected linear RLC netlist on the CPU and compare two timestep sizes. This engine runs without PSCAD."):
        st.session_state.pop("aeg_emt_rlc_result", None)
        try:
            with st.spinner("Solving both transient grids…"):
                meta, frame = run_transient(circuit)
                if circuit.digest == sha256(example).hexdigest():
                    meta["analytic_reference"] = demo_reference(frame)
                meta["source_filename"] = source_name
                meta["original_netlist_sha256"] = original_hash
                meta["event"] = event if event else {"type": "sources as specified in netlist"}
                st.session_state.aeg_emt_rlc_result = (identity, meta, frame)
                st.session_state[scope+"_surface"] = "Waveforms"
        except ValueError as exc:
            st.error(str(exc))
            return
    last = st.session_state.get("aeg_emt_rlc_result")
    solved = last is not None and last[0] == identity
    options = ["Schematic", "Netlist", "Waveforms"] if solved else ["Schematic", "Netlist"]
    previous = st.session_state.get("aeg_emt_rlc_view")
    default = previous[1] if previous and previous[0] == identity and previous[1] in options else "Schematic"
    surface = st.radio("EMT document", options, index=options.index(default), horizontal=True, key=scope+"_surface")
    st.session_state.aeg_emt_rlc_view = (identity, surface)
    if surface == "Schematic":
        drawing, inventory = st.columns([1.4, 1])
        drawing.graphviz_chart(circuit_topology(circuit), use_container_width=True)
        inventory.dataframe(pd.DataFrame([{"Element": e.name, "+ node": e.positive, "− node": e.negative,
                            "Value": f"{e.values[0]:g} " + {"R": "Ω", "L": "H", "C": "F"}[e.kind]
                            if e.kind in "RLC" else e.waveform.upper()} for e in circuit.elements]),
                            hide_index=True, use_container_width=True)
        st.caption("Shared node labels show electrical connections. Positive element current flows from the + terminal to the − terminal.")
        return
    if surface == "Netlist":
        st.code(data.decode("utf-8-sig"), language=None)
        name = Path(source_name).stem+"-pulse.cir" if event else source_name
        st.download_button("Download circuit netlist", data, file_name=name, mime="text/plain", key=scope+"_input")
        st.caption("Initialization solves the DC operating point. Values are in ohms, henries and farads. "
                   "Voltage and current sources accept DC, piecewise-linear or sinusoidal inputs.")
        return
    if not solved:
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
