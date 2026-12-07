"""Open a vendor case, inspect its source topology, and replay supported saved states."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.case_exchange import DEMO_NAMES, FORMATS, MAX_UPLOAD, circuit_neighborhood, inspect_case, inspect_upload

COLUMN_NAMES = {"bus_id": "Source bus ID", "bus_number": "Bus number", "name": "Bus name", "nominal_kv": "Nominal kV",
                "companion_name": "Bus name in matching export",
                "from_bus": "From bus", "to_bus": "To bus", "kind": "Type", "circuit_id": "Source circuit ID",
                "reader_uid": "Reader row ID", "branch_id": "Source equipment ID", "in_service": "In service",
                "source_voltage_pu": "Source voltage (pu)", "source_angle_deg": "Source angle (°)",
                "stored_voltage_pu": "Stored voltage (pu)", "stored_angle_deg": "Stored angle (°)",
                "replay_voltage_pu": "Replayed voltage (pu)", "replay_angle_deg": "Replayed angle (°)",
                "voltage_pu": "Replayed voltage (pu)", "angle_deg": "Replayed angle (°)",
                "rating_a_mva": "Rating A (MVA)", "rate_a_mva": "Rating 1 (MVA)", "rating_a": "Rating 1 (A)",
                "rating_mva": "Rating 1 (MVA)", "loading_percent": "Loading (% rating A)", "status": "Source status"}


@st.cache_data(show_spinner=False, max_entries=8)
def public_case(fmt: str, replay: bool) -> dict:
    """Cache only bundled public models, including their recorded study metadata."""
    return inspect_case(fmt, replay=replay)


def show_case(report: dict, fmt: str, replay: bool) -> None:
    """Render source records and keep replay comparisons and scope visible."""
    buses = pd.DataFrame(report["buses"])
    branches = pd.DataFrame(report["branches"])
    metrics = st.columns(3)
    metrics[0].metric("Source buses", f"{len(buses):,}")
    metrics[1].metric("Two-terminal records shown", f"{len(branches):,}")
    base = report["summary"].get("base_mva")
    if base is not None:
        metrics[2].metric("System base", f"{base:g} MVA")
    if fmt == "olx":
        st.caption("OLX equipment IDs and switch positions come from the XML. Any stored voltage is a source field. "
                   "Use Short circuit with a supported sequence model to calculate bus fault currents.")
        if report["inventory_only"]:
            st.write("Additional source records counted outside the one-line")
            st.dataframe(pd.DataFrame(report["inventory_only"].items(), columns=["Record type", "Count"]), hide_index=True)
    elif fmt == "epc" and replay:
        run = report["replay"]
        if run["status"] == "source_bus_state_matched":
            st.success("AC replay matched the stored bus voltages and relative angles within the stated tolerances.")
        else:
            st.warning("AC replay status · " + run["status"].replace("_", " "))
        if "max_vm_error_pu" in run:
            st.write(f"Maximum bus differences were {run['max_vm_error_pu']:.7f} pu and {run['max_angle_error_deg']:.6f}°.")
        check = report.get("companion_check")
        if check:
            delta = check["maximum_absolute_error"]
            st.write(f"Across {check['circuits_compared']:,} circuits, the largest terminal differences from the companion "
                     f"export were {max(delta['from_mw'], delta['to_mw']):.5f} MW and "
                     f"{max(delta['from_mvar'], delta['to_mvar']):.5f} Mvar.")
            if not check["matched"]:
                st.warning("The independent terminal-flow comparison exceeded its study tolerance.")
        st.caption(run["study"])
    elif fmt in {"aux", "pwb"} and replay:
        summary = report["summary"]
        st.success(f"Completed the AC replay of the {DEMO_NAMES[fmt]} PowerWorld case.")
        st.write(f"Maximum voltage difference from the stored source state was {summary['max_voltage_difference_pu']:.7f} pu.")
        st.write(f"Maximum differences across both terminals were {summary['max_terminal_p_difference_mw']:.5f} MW "
                 f"and {summary['max_terminal_q_difference_mvar']:.5f} Mvar.")
        if fmt == "aux":
            st.caption("The separate terminal-flow check uses archived source phasors and circuit parameters. "
                       "The replay holds the recorded control modes.")
        else:
            st.caption("The PWB reader omits the reference-bus designation. The matching June 2016 release identifies "
                       "bus 1 as the reference and supplies the independent MATPOWER terminal flows for this check.")
    else:
        st.caption("Inventory view. Any displayed source voltage was read from the case file.")
    if not replay and report["summary"].get("reference_bus_count") == 0:
        st.warning("The reader identified no reference bus. This inventory cannot establish a solvable power-flow case.")
    limitations = report.get("replay_limitations", [])
    if limitations:
        st.warning("Items requiring native review · " + " · ".join(map(str, limitations)))
    if buses.empty:
        raise ValueError("A complete case must contain at least one bus.")
    labels = {}
    for row in buses.to_dict("records"):
        bus = row["bus_id"]
        number = row.get("bus_number")
        display_id = number if pd.notna(number) and number != 0 else bus
        name = row.get("name") or row.get("companion_name")
        labels[bus] = f"{display_id} · {name}" if name and str(name) != str(display_id) else str(display_id)
    center = st.selectbox("Inspect a source bus", list(labels), format_func=labels.get, key=f"vendor-bus-{report['source_sha256']}")
    graph, visible, neighbors = circuit_neighborhood(buses, branches, center)
    st.graphviz_chart(graph, use_container_width=True)
    st.caption(f"Electrical one-line · {min(neighbors, 24)} of {neighbors} immediate neighbors · "
               f"{len(visible)} circuit records shown. Dashed red circuits are explicitly open or out of service.")
    equipment = report.get("devices") or report.get("generators") or []
    tabs = st.tabs(["Circuits in view", "Source buses", "Source circuits"] + (["Other equipment"] if equipment else []))
    local, all_buses, all_branches = tabs[:3]
    local.dataframe(visible.rename(columns=COLUMN_NAMES), hide_index=True, use_container_width=True)
    all_buses.dataframe(buses.rename(columns=COLUMN_NAMES), hide_index=True, use_container_width=True)
    all_branches.dataframe(branches.rename(columns=COLUMN_NAMES), hide_index=True, use_container_width=True)
    if equipment:
        tabs[3].dataframe(pd.DataFrame(equipment), hide_index=True, use_container_width=True)
    with st.expander("Case identity, diagnostics and study settings"):
        st.json({k: v for k, v in report.items() if k not in {"buses", "branches", "generators", "loads", "shunts", "devices"}})
    st.download_button("Download case report", json.dumps(report, indent=2, allow_nan=False), mime="application/json",
                       file_name=f"{fmt}-{report['source_sha256'][:12]}.json")


def show_workbench(fmt: str) -> None:
    """Handle bundled examples and optionally session-local file imports on private instances."""
    private = os.getenv("GNN_ENABLE_CASE_UPLOAD") == "1"
    custom = private and st.radio("Case source", ["Bundled example", "My case"], horizontal=True) == "My case"
    if not custom:
        st.write(f"**{DEMO_NAMES[fmt]}**")
    uploaded = None
    if custom:
        uploaded = st.file_uploader(f"Select a .{fmt} case", type=[fmt], key=f"vendor-file-{fmt}")
        if uploaded is None:
            st.session_state.pop("vendor_private_report", None)
            return
        if not 0 < uploaded.size <= MAX_UPLOAD:
            st.session_state.pop("vendor_private_report", None)
            st.error("The file must be between 1 byte and 32 MiB for this interface. See the format guide for the local reader limits.")
            return
    replay = False
    hz = 60.0
    if fmt in {"epc", "aux", "pwb"}:
        help_text = ("Hold the recorded control state and compare solved voltages to the EPC bus state."
                     if fmt == "epc" else f"Available for the fingerprinted {DEMO_NAMES[fmt]} {fmt.upper()} case.")
        replay = st.checkbox("Replay saved AC state", value=False, key=f"replay-{fmt}", help=help_text)
        if custom and fmt == "epc" and replay:
            hz = st.number_input("Study frequency (Hz)", min_value=1.0, max_value=400.0, value=60.0)
    with st.spinner("Reading the case and preparing its source records…"):
        if custom:
            data = uploaded.getvalue()
            key = (fmt, hashlib.sha256(data).hexdigest(), replay, hz)
            previous = st.session_state.get("vendor_private_report")
            if previous is None or previous[0] != key:
                st.session_state.pop("vendor_private_report", None)
                if not st.button("Read my case", type="primary"):
                    return
                result = inspect_upload(fmt, data, replay=replay, frequency_hz=hz)
                st.session_state["vendor_private_report"] = (key, result)
            report = st.session_state["vendor_private_report"][1]
        else:
            st.session_state.pop("vendor_private_report", None)
            report = public_case(fmt, replay)
    show_case(report, fmt, replay)


def show_vendor_cases() -> None:
    """Route vendor file families to the relevant case loader or source-record inspector."""
    from GNN.aeg_file_menu import request_study_files

    st.subheader("Vendor case inspector")
    vendor = st.radio("Study software", ["PSS®E", "PSCAD", "GE PSLF", "PowerWorld", "ASPEN OneLiner"],
                      horizontal=True, key="aeg_vendor_family",
                      help="Choose the software that produced the files. Each study accepts a different set of inputs.")
    if vendor == "PSS®E":
        st.markdown("**Steady state** · Eligible PTI 32/33 RAW cases run in pandapower. RAW 34/35 and RAWX 35 open for source inspection and load edits.")
        st.markdown("**Contingencies** · Pair a qualified AC case with a CON file of supported single branch openings.")
        st.markdown("**Dynamics** · Match a supported RAW and DYR. Set a balanced fault in Dynamics or attach a single-fault IDV or numeric psspy excerpt, then run ANDES. Full response files or Python automation require PSS®E.")
        actions = (
            ("Steady state", "Open power-flow files", "Choose a network RAW to open as an AC case or a source document."),
            ("Contingencies", "Open contingency files", "Choose a supported network and its named CON or CSV outages."),
            ("Dynamics", "Open dynamics files", "Choose the original network and matching DYR machine and control models."),
        )
        for col, (study, title, hint) in zip(st.columns(len(actions)), actions, strict=True):
            col.button(title, key=f"aeg_psse_files_{study}", on_click=request_study_files, args=(study,),
                       icon=":material/folder_open:", use_container_width=True, help=hint)
        return
    if vendor == "PSCAD":
        st.markdown("**EMT projects** · Open a PSCX case, a PSLX library or a PSWX workspace. Attach the matching projects and libraries. Native execution uses a configured PSCAD host.")
        st.markdown("**Recorded channels** · Load the INF channel index and numbered ASCII OUT blocks from the same run. These waveforms can be reviewed without a PSCAD installation.")
        st.button("Open EMT files", icon=":material/folder_open:", on_click=request_study_files, args=("EMT",),
                  help="Select a PSCAD project, its dependencies, or an INF index and the matching OUT files.")
        return
    if vendor == "GE PSLF":
        fmt = "epc"
        st.caption("Inspect full EPC text exports and replay eligible fixed-control power-flow cases.")
    elif vendor == "PowerWorld":
        fmt = st.selectbox("Case format", ["pwb", "aux"], format_func=FORMATS.get,
                           help="PWB is a binary case. AUX is a text data exchange file. Replay is qualified for identified public exports.")
    else:
        fmt = "olx"
        st.caption("Inspect the inventory in a full OLX export below. For a fault calculation, open the sequence case in Short circuit.")
        st.button("Open short-circuit files", icon=":material/folder_open:", on_click=request_study_files, args=("Short circuit",),
                  help="Choose a full OLX sequence case, or an OLR and its changes for the native OneLiner worker.")
    with st.expander("Open your own case"):
        st.write("On a private instance, select My case to inspect a source file. Uploaded files are processed on the running instance.")
        st.code("GNN_ENABLE_CASE_UPLOAD=1 .venv/bin/python -m streamlit run GNN/app_streamlit_gnn_powergrid.py", language="bash")
    try:
        show_workbench(fmt)
    except (OSError, ImportError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        st.error(f"The selected case could not be displayed. {exc}")
