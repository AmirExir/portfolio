"""Streamlit study desk for native ASPEN projects and reproducible bus short circuits."""
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .aspen_case import inspect_olx
from .aspen_fault import FaultSpec, solve_olx_fault
from .aspen_study import AspenDocument, native_python, native_study, open_aspen
from .case_exchange import circuit_neighborhood

EXAMPLE = Path(__file__).resolve().parent / "demo" / "formats" / "aspen_fault_example.olx"
TYPES = {"3PH": "Three-phase (ABC)", "LL-BC": "Line-to-line (B–C)",
         "1LG-A": "Line-to-ground (A–G)", "2LG-BC": "Double-line-to-ground (BC–G)"}
PORTABLE = "Classical sequence network · local CPU"
NATIVE = "ASPEN OneLiner · licensed Windows"


def _render_result(report: dict, key: str) -> None:
    st.subheader("Fault currents", help="Each phasor gives RMS current magnitude in kA and angle in degrees for one phase at the fault.")
    for col, phase in zip(st.columns(3), report["phase_currents"], strict=True):
        col.metric(f"Phase {phase['phase']} RMS", f"{phase['rms_ka']:.5f} kA")
    table = pd.DataFrame(report["phase_currents"]).rename(
        columns={"phase": "Phase", "rms_ka": "RMS fault current (kA)", "angle_deg": "Phase angle (°)"})
    diagram, readings = st.columns([1, 1.3], vertical_alignment="center")
    fig = go.Figure()
    colors = {"A": "#148978", "B": "#4686c5", "C": "#db8e38"}
    for row in report["phase_currents"]:
        angle, current = row["angle_deg"], row["rms_ka"]
        if angle is not None and current > 0:
            phase = row["phase"]
            fig.add_scatterpolar(r=[0, current], theta=[angle, angle], mode="lines+markers", name=f"Phase {phase}",
                                 line=dict(width=3, color=colors.get(phase)), hovertemplate="%{r:.5f} kA · %{theta:.2f}°<extra>%{fullData.name}</extra>")
    fig.update_layout(height=235, margin=dict(l=30, r=30, b=25, t=22), showlegend=False,
                      polar=dict(radialaxis=dict(rangemode="tozero", ticksuffix=" kA"),
                                 angularaxis=dict(rotation=0, direction="counterclockwise")))
    diagram.plotly_chart(fig, use_container_width=True, key=key+"_phase_vectors")
    readings.markdown("**Phase current phasors**")
    readings.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(f"{report['engine']} · {report['created_utc']}")
    a, b = st.columns(2)
    a.download_button("Download study JSON", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                      "aspen_bus_fault.json", "application/json", key=f"{key}_json")
    # Carry basic traceability with each CSV row even when shared without its JSON report.
    table["Bus GUID"] = report["bus_guid"]
    table["Fault"] = report["fault"]
    table["Event"] = report.get("event_name")
    table["Pre-fault outage line GUID"] = report.get("prefault_outage_line_guid")
    table["Base file"] = report["inputs"][0]["file"]
    table["File set SHA-256"] = report["file_set_sha256"]
    table["Fault R (Ω)"], table["Fault X (Ω)"] = report["r_ohm"], report["x_ohm"]
    table["Engine"], table["UTC"] = report["engine"], report["created_utc"]
    b.download_button("Download currents CSV", table.to_csv(index=False), "aspen_bus_fault.csv", "text/csv",
                      key=f"{key}_csv")
    with st.expander("Study assumptions and provenance"):
        st.json({k: v for k, v in report.items() if k != "phase_currents"})


def _render_study(doc: AspenDocument, key: str, *, example: bool) -> None:
    if doc.has_unidentified:
        st.warning("The ASPEN v15 format guide does not establish the purpose of the ADR companion. "
                   "The originals are available in the file list. Verify its purpose before reopening this study.")
        return
    available = []
    if doc.inventory is not None and (len(doc.files) == 1 or doc.faults):
        available.append(PORTABLE)
    if native_python() is not None and not doc.faults:
        available.append(NATIVE)
    if not available:
        st.info("To open this native case or apply its change files, run AEGLab on a licensed Windows host "
                "with AEGLAB_ASPEN_PYTHON set to its OlxAPI Python executable. You can also export a working "
                "full OLX from OneLiner and open it here.")
        return
    engine = st.selectbox("Short-circuit engine", available, key=f"{key}_engine",
                          help="The portable engine solves supported full OLX sequence networks. Native case runs use a configured ASPEN OneLiner installation.")
    case = doc.inventory
    if engine == NATIVE:
        if st.button("Read working case in OneLiner", key=f"{key}_inspect"):
            st.session_state.pop(f"{key}_native_case", None)
            st.session_state.pop(f"{key}_result", None)
            try:
                with st.spinner("Opening the base and applying its change files…"):
                    metadata, buf = native_study(doc, "inspect")
                    case = inspect_olx(buf)
                st.session_state[f"{key}_native_case"] = (case, buf, metadata)
            except (ValueError, OSError) as exc:
                st.error(str(exc))
        native = st.session_state.get(f"{key}_native_case")
        if native is None:
            st.caption("Read the working case to select a fault bus by its source GUID.")
            return
        case, buf, metadata = native
        st.download_button("Save working OLX export", buf, "working_case.olx", "application/xml", key=f"{key}_olx")
    else:
        st.caption("Local solver for synchronous sources and transmission lines with explicit sequence data. "
                   "Computes the initial symmetrical RMS current at the selected bus.")
    rows = case.buses.to_dict("records")
    labels = {row["bus_id"]: f"{row['bus_number']} · {row['name']} · {row['nominal_kv']:g} kV"
              for row in rows}
    event_name = None
    event = None
    if doc.faults:
        choices = dict(doc.faults)
        event_name = st.selectbox("ASPEN FLT event", list(choices), key=key+"_flt")
        event = choices[event_name]
        bus = event.bus_id
        st.caption(f"Selected bolted {TYPES[event.connection]} fault at {labels[bus]} · intact OLX network")
    else:
        bus = st.selectbox("Faulted bus", options=list(labels), format_func=labels.get,
                           index=(1 if example and len(rows) > 1 else 0), key=f"{key}_bus")
    outage = None
    drawn = case.branches
    if engine == PORTABLE and event is None:
        lines = (case.branches if case.branches.empty else
                 case.branches[case.branches.kind.eq("LINE") & case.branches.status.eq("In service")])
        line_labels = {row.branch_id: f"{labels[row.from_bus]} → {labels[row.to_bus]} · circuit {row.circuit_id}"
                       for row in lines.itertuples()}
        outage = st.selectbox("Pre-fault network condition", [None, *line_labels],
                              format_func=lambda uid: "Intact" if uid is None else "Open " + line_labels[uid],
                              key=f"{key}_outage", help="Remove one in-service line before assembling all required sequence networks.")
        if outage is not None:
            drawn = case.branches.copy()
            drawn.loc[drawn.branch_id == outage, "status"] = "Out of service"
    with st.expander("One-line and case inventory", expanded=True):
        graph, _, _ = circuit_neighborhood(case.buses, drawn, bus)
        drawing, inventory = st.columns([1.2, 1])
        drawing.graphviz_chart(graph, use_container_width=True)
        inventory.caption(f"{len(rows):,} buses · {len(drawn):,} circuits · selected bus and up to 24 neighbors")
        inventory.dataframe(case.buses[["bus_number", "name", "nominal_kv"]].rename(
            columns={"bus_number": "Bus", "name": "Name", "nominal_kv": "Base kV"}), hide_index=True, use_container_width=True)
    with st.expander("Sequence case records"):
        st.dataframe(case.buses, use_container_width=True, hide_index=True)
        st.dataframe(drawn, use_container_width=True, hide_index=True)
        st.json(case.inventory)
    if event:
        kind, r, x = event.connection, event.r_ohm, event.x_ohm
    else:
        kind = st.selectbox("Fault connection", list(TYPES), format_func=TYPES.get, key=f"{key}_{engine}_kind")
        cols = st.columns(2)
        r = cols[0].number_input("Fault resistance (Ω)", min_value=0., value=0., key=f"{key}_r")
        x = cols[1].number_input("Fault reactance (Ω)", value=0., key=f"{key}_x")
    v = None
    if engine == PORTABLE:
        v = st.number_input("Prefault voltage (pu)", min_value=.000001, value=1., key=f"{key}_v")
    else:
        st.caption("The native engine uses the configured OneLiner fault preferences. Review these on the study host.")
    request = (doc.digest, case.source_sha256, engine, bus, kind, r, x, v, outage, event_name)
    if st.button("Run short circuit", key=f"{key}_run", type="primary",
                 help="Apply the chosen fault connection and impedance at this bus. Inspect the three phase-current phasors in kA."):
        st.session_state.pop(f"{key}_result", None)
        try:
            with st.spinner("Solving the selected bus fault…"):
                if engine == NATIVE:
                    report, _ = native_study(doc, "fault", {"bus_guid": bus, "connection": kind, "r_ohm": r, "x_ohm": x})
                else:
                    report = solve_olx_fault(doc.files[doc.filename], FaultSpec(bus, kind, r, x, v, outage))
            if event_name:
                report["event_name"] = event_name
            report.update(inputs=doc.manifest, file_set_sha256=doc.digest, inspected_case_sha256=case.source_sha256)
            st.session_state[f"{key}_result"] = (request, report)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    last = st.session_state.get(f"{key}_result")
    if last and last[0] == request:
        _render_result(last[1], key)


def render_aspen(doc: AspenDocument) -> None:
    """Display a source identified ASPEN project and its eligible study engines."""
    st.subheader("OneLiner short circuit")
    st.caption(f"{doc.filename} · {len(doc.files)} source file(s)")
    with st.expander("Source files and application order", expanded=len(doc.files) > 1 or doc.inventory is None):
        st.dataframe(pd.DataFrame(doc.manifest), use_container_width=True, hide_index=True)
        for i, (name, content) in enumerate(doc.files.items()):
            st.download_button(f"Save original {name}", content, name, "application/octet-stream",
                               key=f"aspen_{doc.digest}_src_{i}")
    _render_study(doc, f"aspen_{doc.digest}", example=False)


def render_fault_example() -> None:
    """Open the independent, documented two-bus teaching case on the local fault engine."""
    st.subheader("Two-bus short-circuit benchmark")
    st.caption("This study uses its own 115 kV case with explicit generator and line impedances. "
               "For another system, choose Open study files and select the ASPEN base and matching changes.")
    content = EXAMPLE.read_bytes()
    doc = open_aspen({EXAMPLE.name: content}, EXAMPLE.name)
    st.download_button("Download example OLX", content, EXAMPLE.name, "application/xml", key="aeg_fault_example_file")
    flt = EXAMPLE.with_suffix(".flt")
    st.download_button("Download example fault FLT", flt.read_bytes(), flt.name, "text/plain")
    _render_study(doc, "aeg_fault_example", example=True)
