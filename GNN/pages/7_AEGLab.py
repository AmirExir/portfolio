"""AEGLab interactive study desk for source-identified network models."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.aeg_file_menu import activate_demo, initial_case, open_case_button, save_menu
from GNN.aeg_scenario import scenario_controls
from GNN.aeg_studies import StudyLimits, contingency_batch_limit
from GNN.aeg_workspace import Workspace
from GNN.aeg_meter_ui import meter_caption, meter_controls
from GNN.network_drawing import network_figure

EQUIPMENT_GROUPS = {"gen": "Voltage-controlled generators", "sgen": "Fixed-power generators",
                    "ext_grid": "Reference sources", "shunt": "Shunts", "switch": "Switches", "load": "Loads"}


def table_label(key: str) -> str:
    """Label native equipment tables for engineers while preserving their original keys."""
    return EQUIPMENT_GROUPS.get(key, key)


def invoke(ws: Workspace, action: str, *, refresh: bool = True, **params: object) -> None:
    """Apply a GUI action then refresh every view to the same state."""
    try:
        with st.spinner("Running AC study…" if action.startswith("run_") else "Updating working view…"):
            message = ws.execute(action, **params)
    except (ValueError, KeyError, RuntimeError) as exc:
        st.error(str(exc))
        return
    st.session_state.aeg_output = [*st.session_state.get("aeg_output", []), message][-20:]
    st.toast(message)
    if refresh:
        st.rerun()


def study_controls(ws: Workspace) -> None:
    """Configure the working criteria and run independent contingencies from the sidebar."""
    with st.container():
        with st.expander("Study criteria"):
            st.caption("Engineering screening bands. Use limits and equipment ratings applicable to your study.")
            if st.button("Use ERCOT transmission voltage bands"):
                # This applies the absolute voltage check only. Thermal inputs are study-specific.
                ws.set_limits(StudyLimits(thermal_percent=ws.limits.thermal_percent,
                                          post_rating=ws.limits.post_rating, min_kv_exclusive=100.))
                st.session_state.aeg_limit_form = st.session_state.get("aeg_limit_form", 0) + 1
            st.caption("ERCOT Planning Guide §4.1.1.4(1)(a–b) applies these absolute voltage bands above 100 kV. "
                       "Select thermal ratings separately. [Criteria and applicability](https://github.com/AmirExir/portfolio/blob/main/GNN/ERCOT_CRITERIA.md)")
            cfg = asdict(ws.limits)
            with st.form(f"aeg_limits_{ws.case.source_sha256}_{st.session_state.get('aeg_limit_form', 0)}"):
                for field, label in (("low_pu", "Base minimum (pu)"), ("high_pu", "Base maximum (pu)"),
                                     ("post_low_pu", "Post-contingency minimum (pu)"),
                                     ("post_high_pu", "Post-contingency maximum (pu)"),
                                     ("thermal_percent", "Thermal limit (% applied rating)"),
                                     ("min_kv_exclusive", "Voltage check above (kV)")):
                    cfg[field] = st.number_input(label, value=float(cfg[field]), format="%.3f")
                options = ["continuous", "emergency"]
                cfg["post_rating"] = st.selectbox("Post-contingency rating", options, index=options.index(cfg["post_rating"]))
                if st.form_submit_button("Apply criteria"):
                    try:
                        ws.set_limits(StudyLimits(**cfg))
                    except ValueError as exc:
                        st.error(str(exc))
        with st.expander("N−1 contingencies"):
            inventory = ws.case.equipment
            flag = inventory.equipment_id.map(ws.edits).astype("boolean")
            eligible = inventory.loc[flag.where(flag.notna(), inventory.in_service).astype(bool), "equipment_id"].tolist()
            limit = contingency_batch_limit(ws.case)
            outages = st.multiselect("Outage equipment IDs", eligible, max_selections=limit,
                                     key=f"aeg_outages_{ws.case.source_sha256}",
                                     help="Each selected element is independently opened or taken out of service on the same working case.")
            st.caption(f"Up to {limit} independent outages per batch.")
            if st.button("Run selected contingencies", disabled=not outages, use_container_width=True):
                invoke(ws, "run_contingencies", refresh=False, outages=outages)
        if ws.change_count:
            with st.expander(f"Working changes ({ws.change_count})"):
                st.dataframe(pd.DataFrame(ws.edits.items(), columns=["Equipment ID", "In service / closed"]),
                             hide_index=True, use_container_width=True)
                if ws.parameters:
                    st.json(ws.parameters)
                if st.button("Undo last change", disabled=not ws.edit_history):
                    invoke(ws, "undo_edit", refresh=False)


def equipment_picker(ws: Workspace, *, key: str) -> str | None:
    """Search source IDs, terminal bus IDs, equipment names and types."""
    inventory = ws.case.equipment
    groups = {"Buses": inventory.pp_table.eq("bus"), "Branches": inventory.equipment_id.isin(ws.case.branches.branch_id)}
    for table in inventory.pp_table.unique():
        mask = inventory.pp_table.eq(table)
        if table != "bus" and not groups["Branches"][mask].all():
            groups[str(table)] = mask
    group = st.selectbox("Equipment group", list(groups), format_func=table_label, key=key + "_group")
    rows = inventory[groups[group]]
    labels = {}
    for item in rows.itertuples(index=False):
        terminals = [str(int(x)) for x in (item.from_bus, item.to_bus) if pd.notna(x)]
        if not terminals and pd.notna(item.bus_id):
            terminals = [str(int(item.bus_id))]
        name = str(item.name) if pd.notna(item.name) else ""
        parts = [str(item.equipment_id), name, " → ".join(terminals)]
        labels[item.equipment_id] = " · ".join(dict.fromkeys(p for p in parts if p))
    options = list(labels)
    focused = ws.focus_branch if group == "Branches" else f"bus:{ws.focus_bus}"
    return st.selectbox("Find equipment by ID, name or terminal", options,
                            index=options.index(focused) if focused in labels else 0, format_func=labels.get,
                            key=key + "_id")


def property_editor(ws: Workspace, uid: str, key: str) -> None:
    """Edit only independent electrical inputs supported by the active solver."""
    fields = ws.editable_values(uid)
    if not fields:
        return
    labels = {"p_mw": "Active power (MW)", "q_mvar": "Reactive power (Mvar)", "vm_pu": "Regulated voltage (pu)"}
    # Refresh field values after undo or scenario replacement.
    with st.form(key + repr(fields)):
        values = {name: st.number_input(labels[name], value=value, format="%.6f") for name, value in fields.items()}
        if st.form_submit_button("Apply setpoints"):
            invoke(ws, "set_parameters", equipment_id=uid, values=values)


def network_view(ws: Workspace) -> None:
    """Coordinate the equipment browser, fitted one-line drawing and selected properties."""
    key = f"aeg_diagram_{ws.case.source_sha256}_{st.session_state.aeg_file_revision}"
    items = ws.working_equipment(include_readings=True)
    items["working_in_service"] = items.equipment_id.map(ws.edits).astype("boolean").fillna(items.in_service)
    if ws.report and ws.report["outage"]:
        items.loc[items.equipment_id.eq(ws.report["outage"]), "working_in_service"] = False
    with st.container(key="aeg_network"):
        explorer, canvas = st.columns([1, 3.7], gap="medium")
        with explorer:
            st.markdown("**Network explorer**")
            selected = equipment_picker(ws, key=key)
            a, b = st.columns(2)
            a.button("Open one-line", disabled=selected is None, on_click=ws.execute, args=("focus",),
                     kwargs={"equipment_id": selected}, use_container_width=True)
            b.button("Add to view", disabled=selected is None, on_click=ws.execute, args=("append",),
                     kwargs={"equipment_id": selected}, use_container_width=True)
            st.divider()
            st.markdown("**Drawing extent**")
            st.button("Grow one hop", icon=":material/hub:", on_click=ws.execute, args=("grow",), use_container_width=True)
            a, b = st.columns(2)
            a.button("Whole case", on_click=ws.execute, args=("all",), use_container_width=True)
            b.button("Previous view", disabled=not ws.view_history, on_click=ws.execute, args=("shrink",), use_container_width=True)
            buses, branches = ws.diagram()
            geo = buses[["lon", "lat"]].notna().all().all()
            views = ["One-line", "Geographic atlas"] if geo else ["One-line"]
            geographic = st.radio("Drawing", views, horizontal=True, key=key+"_mode") == "Geographic atlas" if geo else False
            labels = st.checkbox("Bus numbers", value=len(buses) <= 100, key=key+f"_labels_{len(buses) <= 100}")
        with canvas:
            st.caption(f"{'GEOGRAPHIC ATLAS' if geographic else 'ELECTRICAL ONE-LINE'}　 /　 "
                       f"{len(buses):,} of {len(ws.case.buses):,} buses · {len(branches):,} circuits in view")
            layers = meter_controls(len(buses))
            fig = network_figure(buses, branches, center_bus=ws.focus_bus, focused_branch=ws.focus_branch,
                                 geographic=geographic, labels=labels, selectable=True, equipment=items, meters=layers)
            chart = st.plotly_chart(fig, use_container_width=True, theme=None, config={"scrollZoom": True, "displaylogo": False},
                                    on_select="rerun", selection_mode="points", key=key+"_plot")
            st.caption(meter_caption(ws, branches, layers))
            point = next((p.get("customdata") for p in reversed(chart.selection.points)
                          if isinstance(p.get("customdata"), str)), None)
            visible_items = items.bus_id.isin(buses.bus_id) | items.equipment_id.isin(branches.branch_id)
            visible_items |= items.pp_table.eq("switch") & items.from_bus.isin(buses.bus_id) & items.to_bus.isin(buses.bus_id)
            if point and point in set(items.loc[visible_items, "equipment_id"]):
                st.caption(f"Drawing selection · {point}")
                controls = st.columns(4)
                active = ws.active(point)
                if controls[0].button("Center here"):
                    invoke(ws, "focus", equipment_id=point)
                if controls[1].button("Grow here"):
                    invoke(ws, "grow_at", equipment_id=point)
                if controls[2].button("Take out of service" if active else "Place in service"):
                    invoke(ws, "set_service", equipment_id=point, in_service=not active)
                if controls[3].button("Study this outage", disabled=not active):
                    invoke(ws, "run_contingencies", outages=[point])
            if geographic:
                st.caption("Mapped routes follow source coordinates. Unmapped routes join terminal locations.")
            if ws.report:
                st.caption("Low voltage · blue　 High voltage · red　 Thermal overload · orange")
        with explorer:
            if selected:
                with st.expander("Equipment properties"):
                    st.write(selected)
                    active = ws.active(selected)
                    if st.button("Take selected out of service" if active else "Place selected in service"):
                        invoke(ws, "set_service", equipment_id=selected, in_service=not active)
                    property_editor(ws, selected, key + selected)
    with st.expander(f"Equipment at bus {ws.focus_bus}"):
        attached = items[items.bus_id.eq(ws.focus_bus).fillna(False)
                         | items.from_bus.eq(ws.focus_bus).fillna(False)
                         | items.to_bus.eq(ws.focus_bus).fillna(False)]
        st.dataframe(attached[["equipment_id", "kind", "name", "from_bus", "to_bus", "working_in_service"]],
                     hide_index=True, use_container_width=True)


def inventory_view(ws: Workspace) -> None:
    """Present searchable source records and service controls, including terminal switches."""
    key = f"aeg_inventory_{ws.case.source_sha256}"
    inventory = ws.working_equipment()
    branch_ids = set(ws.case.branches.branch_id)
    other = inventory[~inventory.equipment_id.isin(branch_ids) & inventory.pp_table.ne("bus")]
    columns = st.columns([1, 3])
    group = columns[0].selectbox("Equipment table", ["Buses", "Branches", *sorted(other.pp_table.unique())],
                                 format_func=table_label, key=key + "_table")
    query = columns[1].text_input("Filter IDs, names or terminal buses", key=key + "_filter").strip()
    if group == "Buses":
        data = ws.case.buses.drop(columns=["x", "y"], errors="ignore").copy()
    elif group == "Branches":
        data = ws.case.branches.drop(columns=["route_lonlat"], errors="ignore").copy()
        if "equipment_id" not in data:
            data.insert(0, "equipment_id", data.branch_id)
    else:
        data = inventory[inventory.pp_table.eq(group)].copy()
    base_flags = inventory.set_index("equipment_id").in_service
    data["source_in_service"] = data.equipment_id.map(base_flags)
    overlay = data.equipment_id.map(ws.edits).astype("boolean")
    data["working_in_service"] = overlay.where(overlay.notna(), data.source_in_service).astype(bool)
    data = data.drop(columns=["in_service"], errors="ignore")
    if query:
        fields = [c for c in ["equipment_id", "name", "bus_id", "from_bus", "to_bus", "kind", "circuit_id"] if c in data]
        matches = pd.Series(False, index=data.index)
        for col in fields:
            matches |= data[col].astype("string").str.contains(query, case=False, regex=False, na=False)
        data = data[matches]
    st.caption(f"{len(data):,} matching records. Select a row to inspect its one-line or change its working status.")
    table = st.dataframe(data, hide_index=True, use_container_width=True, height=350, on_select="rerun",
                         selection_mode="single-row", key=f"{key}_{group}_{query}")
    if data.empty:
        return
    positions = table.selection.rows
    pos = positions[0] if positions and 0 <= positions[0] < len(data) else 0
    selected = data.equipment_id.iloc[pos]
    item = inventory[inventory.equipment_id.eq(selected)].iloc[0]
    is_switch = item.pp_table == "switch"
    active = ws.active(selected)
    st.write(f"**{selected}** · {('Closed' if active else 'Open') if is_switch else ('In service' if active else 'Out of service')}")
    cols = st.columns(3)
    def open_selected_diagram() -> None:
        ws.execute("focus", equipment_id=selected)
        st.session_state.aeg_pending_section = "One-line & atlas"

    cols[0].button("Open on diagram", use_container_width=True, on_click=open_selected_diagram)
    if cols[1].button(("Open switch" if active else "Close switch") if is_switch else
                      ("Take out of service" if active else "Place in service"), use_container_width=True):
        invoke(ws, "set_service", equipment_id=selected, in_service=not active)
    if cols[2].button("Undo last service edit", disabled=not ws.edit_history, use_container_width=True):
        invoke(ws, "undo_edit")
    property_editor(ws, selected, key + selected + str(st.session_state.aeg_file_revision))
    st.caption("Switch service flags give the open/closed position. A closed switch or in-service element can still be de-energized.")


def results_view(ws: Workspace) -> None:
    """Show study coverage, all device measurements and machine-readable outputs."""
    from GNN.aeg_sweep import show_sweep
    show_sweep(ws)
    report = ws.report
    if not report:
        st.info("Run AC power flow, select N−1 contingencies, or open a full outage result from the sweep.")
        return
    rows = []
    for key, r in ws.reports.items():
        s = r["summary"]
        rows.append({"Scenario": key, "Status": r["status"], "Buses assessed": s["monitored_buses"],
                     "Low": s["low_buses"] if s["monitored_buses"] else None,
                     "High": s["high_buses"] if s["monitored_buses"] else None,
                     "Circuits assessed": s["monitored_branches"],
                     "Overloads": s["overloaded_branches"] if s["monitored_branches"] else None,
                     "Unsupplied buses": s["unsupplied_buses"], "Unrated circuits": s["unrated_branches"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for message in report["diagnostics"]:
        st.warning(str(message))
    st.write(f"**{ws.selected_report}** · {report['status']}")
    solver = report["solver"]
    limits = report["limits"]
    base = report["outage"] is None
    low = limits["low_pu" if base else "post_low_pu"]
    high = limits["high_pu" if base else "post_high_pu"]
    st.caption(f"{solver['engine']} {solver['version']} · {solver['base_mva']:g} MVA system base · "
               f"{low:g}–{high:g} pu at buses above {limits['min_kv_exclusive']:g} kV · "
               f"{limits['thermal_percent']:g}% of the applied circuit rating.")
    st.write(ws.execute("results"))
    with st.expander("Solver assumptions and source-limit checks"):
        for statement in report["assumptions"]:
            st.write(statement)
        if report.get("source_limit_violations"):
            st.dataframe(pd.DataFrame(report["source_limit_violations"]), hide_index=True, use_container_width=True)
    only = st.checkbox("Show violations only", value=False)
    for key, title, status, flag in [("buses", "Bus voltages", "voltage_status", ["Low", "High"]),
                                      ("branches", "Branch loadings", "thermal_status", ["Overloaded"])]:
        frame = pd.DataFrame(report[key])
        st.subheader(title)
        filtered = frame[frame[status].isin(flag)] if only and status in frame else frame
        headings = {"bus_id": "Bus ID", "equipment_id": "Equipment ID", "nominal_kv": "Nominal kV",
                    "vm_pu": "Voltage (pu)", "angle_degree": "Angle (°)", "voltage_status": "Voltage status",
                    "loading_percent": "Loading (% applied rating)", "thermal_status": "Thermal status",
                    "rating_mva": "Applied rating (MVA)", "terminal_max_mva": "Max terminal MVA"}
        st.dataframe(filtered.rename(columns=headings), hide_index=True, use_container_width=True)
        exported = frame.assign(case_id=report["case_id"], source_sha256=report["source_sha256"],
                                created_utc=report["created_utc"], scenario=report["scenario"], outage=report["outage"],
                                solver_version=solver["version"], runner_sha256=solver["runner_sha256"],
                                working_edits=json.dumps(report["edits"]), working_setpoints=json.dumps(report["parameters"]), limits=json.dumps(limits))
        for col in exported.select_dtypes(include=["object", "string"]):
            exported[col] = exported[col].map(lambda v: "'" + v if isinstance(v, str) and
                                              v.lstrip().startswith(("=", "+", "-", "@")) else v)
        st.download_button(f"Download {key} CSV", exported.to_csv(index=False).encode(), file_name=f"{ws.case.case_id}-{key}.csv",
                           mime="text/csv", key=f"aeg_csv_{key}")
    output = dict(case_id=ws.case.case_id, source_sha256=ws.case.source_sha256, selected=ws.selected_report,
                  studies=ws.reports)
    st.download_button("Download complete study JSON", json.dumps(output, allow_nan=False, indent=2).encode(),
                       file_name=f"{ws.case.case_id}-studies.json", mime="application/json")


def main() -> None:
    """Render the active study case and its coordinated engineering views."""
    from GNN.aeg_shell import desk_style, document_title
    st.set_page_config(page_title="AEGLab · Network studies", layout="wide", initial_sidebar_state="collapsed")
    desk_style()
    initial_case()
    ws = st.session_state.aeg_workspace
    doc = st.session_state.get("aeg_native_document")
    if doc is not None:
        from GNN.aeg_native_desk import native_desk
        native_desk(doc)
        return
    header = st.container()
    with st.container(key="aeg_toolbar"):
        buttons = st.columns([1.1, 1, 1.15, 1.6, 1.5, 1.15], gap="small")
        with buttons[0]:
            open_case_button()
        with buttons[1].popover("Save As", icon=":material/save:", use_container_width=True):
            save_menu(ws)
        if buttons[2].button("Edit equipment", icon=":material/edit:", use_container_width=True):
            st.session_state.aeg_pending_section = "Equipment"
        if buttons[3].button("Run AC power flow", icon=":material/play_arrow:", type="primary", use_container_width=True):
            invoke(ws, "run_ac", refresh=False)
        with buttons[4].popover("N−1 / criteria", icon=":material/account_tree:", use_container_width=True):
            study_controls(ws)
            if st.button("All-circuit sweep and reports"):
                st.session_state.aeg_pending_section = "Study results"
                st.rerun()
        if buttons[5].button("GNN screen", icon=":material/memory:", use_container_width=True):
            st.session_state.aeg_pending_section = "GNN screening"
    if ws.reports:
        # The widget follows programmatic selection (new study or assistant action).
        options = list(ws.reports)
        chosen = st.selectbox("Displayed study", options, index=options.index(ws.selected_report),
                              key=f"aeg_display_{ws.case.source_sha256}_{ws.selected_report}")
        if chosen != ws.selected_report:
            ws.selected_report = chosen
            st.rerun()
    if "aeg_pending_section" in st.session_state:
        st.session_state.aeg_section = st.session_state.pop("aeg_pending_section")
    elif "aeg_section" not in st.session_state and "aeg_last_section" in st.session_state:
        # A sidebar solve may rerun the page before the workspace widget is drawn.
        st.session_state.aeg_section = st.session_state.aeg_last_section
    with header:
        document_title(ws.case.name,
                       f"{len(ws.case.buses):,} buses · {len(ws.case.branches):,} branches · {ws.case.net.sn_mva:g} MVA base",
                       ws.change_count, status=ws.report["status"] if ws.report else "Unsolved",
                       scenario=ws.selected_report or "Working case")
    with st.container(key="aeg_nav"):
        section = st.radio("Workspace", ["One-line & atlas", "Equipment", "Model files", "Study results",
                           "Short circuit", "Stability & EMT", "GNN screening", "Study assistant"],
                           horizontal=True, label_visibility="collapsed", key="aeg_section")
    st.session_state.aeg_last_section = section
    if section == "One-line & atlas":
        from GNN.aeg_shell import study_readouts
        study_readouts(ws)
        network_view(ws)
    elif section == "Short circuit":
        from GNN.aeg_fault_ui import render_fault_example
        render_fault_example()
    elif section == "Model files":
        from GNN.aeg_models_ui import model_files_view
        model_files_view(st.session_state.get("aeg_model_set"), ws.case)
    elif section == "Equipment":
        inventory_view(ws)
    elif section == "Study results":
        results_view(ws)
    elif section == "GNN screening":
        from GNN.aeg_gnn_ui import render_gnn
        def open_gnn_case(case_id: str) -> None:
            activate_demo(case_id)
            st.session_state.aeg_pending_section = "GNN screening"
            st.rerun()
        if ws.change_count:
            st.caption("Opening a model-supported library case replaces current working changes. Use Save As to retain them.")
        render_gnn(ws, open_demo=open_gnn_case)
    elif section == "Stability & EMT":
        from GNN.aeg_specialist import show_specialist_studies
        show_specialist_studies(ws.case)
    elif section == "Study assistant":
        from GNN.aeg_assistant import show_study_assistant
        show_study_assistant(ws.case, ws.execute)
    with st.container(key="aeg_output"):
        st.markdown("**Study output**")
        st.caption("AC power flow · pandapower Newton–Raphson · CPU")
        if ws.report:
            st.write(ws.execute("results"))
        elif ws.change_count:
            st.write("Working case changed. Run AC power flow to calculate current voltages and branch loadings.")
        else:
            st.write("Source topology loaded. Run AC power flow to calculate bus voltages and branch loadings.")
        if len(st.session_state.aeg_output) > 1:
            with st.expander("Session messages"):
                st.text("\n".join(st.session_state.aeg_output))
    scenario_controls(ws)
    with st.expander("Source and study assumptions"):
        st.code(ws.case.source_sha256, language=None)
        for note in ws.case.notes:
            st.write(note)


try:
    main()
except (ValueError, OSError, ImportError) as error:
    st.error(f"The requested case or analysis could not be opened. {error}")
