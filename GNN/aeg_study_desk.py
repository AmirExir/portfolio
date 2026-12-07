"""Case-specific study inputs, solver commands and engineering results inside AEGLab."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from .aeg_contingency_file import ContingencySet, read_contingencies
from .aeg_file_menu import request_study_files
from .aeg_studies import StudyLimits, contingency_batch_limit
from .aeg_workspace import Workspace

STUDY_HELP = {
    "Contingencies": "Solve independent steady-state equipment outages and inspect voltage, loading, supply and convergence for each case.",
    "Dynamics": "Simulate a timed fault on a matching dynamic model. ANDES calculates how voltages and machine states evolve after the disturbance.",
    "EMT": "Simulate instantaneous voltage and current in a linear RLC netlist, or open a PSCAD project and its recorded output channels.",
    "Short circuit": "Calculate phase fault-current phasors at a selected bus using the case's source and branch sequence impedances.",
}
FILE_HELP = {
    "Contingencies": "Open a steady-state case and optionally attach a supported .con file or AEGLab outage CSV.",
    "Dynamics": "Choose a PSS®E .raw and its matching .dyr models. Set the fault in the GUI or attach a supported single-fault .idv or .py excerpt.",
    "EMT": "Open a .cir or .net RLC case, a PSCAD project with its libraries, or a channel index with its output files.",
    "Short circuit": "Open a full OLX and optional FLT for classical fault studies. Native OLR and ordered changes require a configured OneLiner host.",
}


def _study_header(title: str, source: str, section: str) -> None:
    label, action = st.columns([3.5, 1], vertical_alignment="center")
    label.subheader(title, help=STUDY_HELP[section])
    label.caption(source)
    action.button("Open study files", icon=":material/folder_open:", key="aeg_inputs_"+section,
                  on_click=request_study_files, args=(section,), use_container_width=True, help=FILE_HELP[section])


def criteria_controls(ws: Workspace) -> None:
    """Apply pre/post limits atomically and invalidate previous assessments."""
    with st.expander("Study criteria"):
        st.caption("Voltage magnitudes are per unit of nominal bus voltage. Thermal limits use the selected branch rating.")
        if st.button("Use ERCOT transmission voltage bands"):
            ws.set_limits(StudyLimits(thermal_percent=ws.limits.thermal_percent,
                                      post_rating=ws.limits.post_rating, min_kv_exclusive=100.))
            st.session_state.aeg_limit_form = st.session_state.get("aeg_limit_form", 0) + 1
        st.caption("ERCOT Planning Guide §4.1.1.4(1)(a–b) applies these absolute voltage bands above 100 kV. "
                   "[Criteria and applicability](https://github.com/AmirExir/portfolio/blob/main/GNN/ERCOT_CRITERIA.md)")
        cfg = asdict(ws.limits)
        with st.form(f"aeg_limits_{ws.case.source_sha256}_{st.session_state.get('aeg_limit_form', 0)}"):
            for left, right in [(("low_pu", "Base minimum (pu)"), ("high_pu", "Base maximum (pu)")),
                                (("post_low_pu", "Post-contingency minimum (pu)"), ("post_high_pu", "Post-contingency maximum (pu)")),
                                (("thermal_percent", "Thermal limit (% applied rating)"), ("min_kv_exclusive", "Voltage check above (kV)"))]:
                for col, (field, label) in zip(st.columns(2), (left, right)):
                    cfg[field] = col.number_input(label, value=float(cfg[field]), format="%.3f")
            options = ["continuous", "emergency"]
            cfg["post_rating"] = st.selectbox("Post-contingency rating", options, index=options.index(cfg["post_rating"]),
                                              help="Choose which source rating applies after an outage. Inspect the report for unrated circuits.")
            if st.form_submit_button("Apply criteria"):
                try:
                    ws.set_limits(StudyLimits(**cfg))
                except ValueError as exc:
                    st.error(str(exc))


def _selected_outages(ws: Workspace, *, from_file: bool) -> None:
    limit = contingency_batch_limit(ws.case)
    file = _outage_file(ws) if from_file else None
    if from_file and file is None:
        return
    inventory = ws.case.equipment
    service = inventory.equipment_id.map(ws.edits).astype("boolean").fillna(inventory.in_service)
    eligible = set(inventory.loc[service, "equipment_id"])
    if file is None:
        candidates = [uid for uid in inventory.equipment_id if uid in eligible]
        labels = {}
    else:
        labels = {uid: f"{name} · {uid}" for name, uid in file.definitions}
        candidates = [uid for uid in labels if uid in eligible]
        inactive = [uid for uid in labels if uid not in eligible]
        if inactive:
            st.warning("Already out of service in this working case: " + ", ".join(inactive))
    selection = st.multiselect("Outage equipment IDs", candidates, format_func=lambda uid: labels.get(uid, uid),
                               default=candidates if file and len(candidates) <= limit else [],
                               max_selections=limit,
                               key=f"aeg_selected_{ws.case.source_sha256}_{file.sha256 if file else 'manual'}")
    st.caption(f"One independent outage per selection · up to {limit} per batch · post-contingency rating {ws.limits.post_rating}.")
    if st.button("Run selected contingencies", disabled=not selection, type="primary", icon=":material/play_arrow:",
                 help="Open each selected item in its own AC study. All runs use the same working base and study criteria."):
        with st.spinner("Solving the working base and the selected N−1 cases…"):
            if "Base case" not in ws.reports:
                ws.execute("run_ac")
            result = ws.execute("run_contingencies", outages=selection, contingency_set=file)
        st.session_state.aeg_output = [*st.session_state.get("aeg_output", []), result][-20:]
        st.rerun()


def _outage_file(ws: Workspace) -> ContingencySet | None:
    current = ws.contingency_set
    upload = st.file_uploader("Contingency definitions", type=["con", "csv"],
                              key="aeg_outage_input_"+ws.case.source_sha256,
                              help="Accepted CON files specify one OPEN BRANCH FROM BUS … TO BUS … CKT … per named contingency.")
    if upload is not None and not 0 < upload.size <= 1024**2:
        st.error("Choose a nonempty file of up to 1 MiB.")
        return None
    if upload is not None and st.button("Load outage definitions"):
        try:
            current = read_contingencies(ws.case, upload.name, upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            return None
        ws.contingency_set = current
    if current:
        st.caption(f"Loaded {current.filename} · {len(current.definitions)} independent named outages on {ws.case.name}.")
    if upload is not None and current and (upload.name != current.filename or sha256(upload.getbuffer()).hexdigest() != current.sha256):
        st.info("Load the selected definitions to replace the previous set.")
        return None
    if current is None:
        first = ws.case.branches.branch_id.iloc[:2].tolist()
        sample = pd.DataFrame([(f"Outage {n}", uid) for n, uid in enumerate(first, 1)], columns=["contingency", "equipment_id"])
        st.download_button("Download outage CSV example for this case", sample.to_csv(index=False), "outages.csv", "text/csv")
    return current


def _contingency_results(ws: Workspace) -> None:
    from .aeg_sweep import study_overview
    reports = {name: report for name, report in ws.reports.items() if report["outage"] is not None}
    if not reports:
        return
    st.markdown("**Solved outage cases**")
    rows = []
    for report in reports.values():
        s = study_overview(report)
        rows.append({"Contingency": report.get("contingency_definition", {}).get("name", report["outage"]),
                     "Outage ID": report["outage"], "Solve status": s["status"], "Minimum V (pu)": s["min_vm_pu"],
                     "Maximum loading (%)": s["max_loading_percent"], "Overloads": s["overloaded_branches"],
                     "Low V": s["low_buses"], "High V": s["high_buses"], "Unsupplied buses": s["unsupplied_buses"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    names = list(reports)
    selected = st.selectbox("Outage to inspect", names, index=names.index(ws.selected_report) if ws.selected_report in reports else 0,
                            key=f"aeg_outage_inspect_{ws.case.source_sha256}_{ws.selected_report}")
    report = reports[selected]
    def open_view(section: str) -> None:
        ws.selected_report = selected
        st.session_state.aeg_pending_section = section
    diagram, tables = st.columns(2)
    diagram.button("View outage one-line", icon=":material/account_tree:", on_click=open_view, args=("One-line & atlas",))
    tables.button("View detailed results", icon=":material/table_chart:", on_click=open_view, args=("Study results",))
    for message in report["diagnostics"]:
        st.warning(str(message))


def _contingencies(ws: Workspace) -> None:
    from .aeg_sweep import show_sweep
    _study_header("Contingency analysis", f"{ws.case.name} · pandapower Newton–Raphson · CPU", "Contingencies")
    choices = ["Selected equipment", "Contingency file", "All circuits"]
    mode = st.radio("Contingency set", choices, index=1 if ws.contingency_set else 0, horizontal=True,
                    key=f"aeg_outage_mode_{ws.case.source_sha256}_{st.session_state.get('aeg_file_revision', 0)}")
    with st.expander("Working network and outage equipment"):
        data = ws.working_equipment()
        term = st.text_input("Find outage equipment by ID or name", key=f"aeg_outage_find_{ws.case.source_sha256}").strip()
        if term:
            data = data.loc[data.equipment_id.str.contains(term, regex=False, case=False) |
                            data.name.str.contains(term, regex=False, case=False, na=False)]
        st.caption(f"Showing {min(len(data), 250):,} of {len(data):,} matching records in {ws.case.name}.")
        visible = data.head(250)[["equipment_id", "kind", "name", "in_service"]].copy()
        st.dataframe(visible.rename(columns={"equipment_id": "Equipment ID", "kind": "Type", "name": "Name",
                                             "in_service": "In service"}), hide_index=True, use_container_width=True)
    criteria_controls(ws)
    if mode == "All circuits":
        show_sweep(ws, expanded=True)
    else:
        _selected_outages(ws, from_file=mode == "Contingency file")
    _contingency_results(ws)


def _dynamics() -> None:
    from .aeg_model_set import open_model_set
    from .aeg_specialist import andes_python, _kundur, _pair
    group = st.session_state.get("aeg_model_set")
    sources = ["Three-bus RAW and DYR example", "Kundur two-area benchmark"]
    if group and group.family == "PSS®E":
        sources.insert(0, "Current PSS®E model files")
    _study_header("Dynamic stability", "Positive-sequence transient and modal analysis · ANDES · CPU", "Dynamics")
    if andes_python():
        st.caption("ANDES worker configured · live simulations available on this host")
    else:
        st.info("This host displays recorded dynamic results and inspects matched model files. Live simulation needs the "
                "separate ANDES 2.0.0 environment. The Mac launcher uses it when installed.")
    chosen = st.radio("Dynamics study model", sources, horizontal=True,
                      help="Choose the source model for the fault study. The examples have their own network and machine data.")
    if chosen == "Kundur two-area benchmark":
        _kundur()
    else:
        if chosen == "Three-bus RAW and DYR example":
            inputs = Path(__file__).with_name("demo") / "psse"
            group = open_model_set("three_bus.raw", {name: (inputs / name).read_bytes() for name in ("three_bus.raw", "three_bus.dyr")})
        _pair(group)


def study_workspace(ws: Workspace, section: str) -> None:
    """Show only the chosen study's model, supported actions, calculations and outputs."""
    try:
        if section == "Contingencies":
            _contingencies(ws)
        elif section == "Dynamics":
            _dynamics()
        elif section == "EMT":
            from .aeg_free_emt import show_free_emt
            from .aeg_specialist import show_emt
            _study_header("Electromagnetic transients", "Circuit schematic and time-domain channels", "EMT")
            source = st.radio("EMT study", ["Linear RLC circuit", "PSCAD project or channels"], horizontal=True)
            if source == "Linear RLC circuit":
                show_free_emt()
            else:
                show_emt()
        elif section == "Short circuit":
            from .aeg_fault_ui import render_fault_example
            _study_header("Short-circuit analysis", "Sequence-network bus faults · RMS phase currents", "Short circuit")
            render_fault_example()
        else:
            raise ValueError(f"Unknown study section {section}.")
    except (ValueError, RuntimeError, OSError, ArithmeticError) as exc:
        st.error(f"Study unavailable. {exc}")
