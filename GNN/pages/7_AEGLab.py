"""AEGLab interactive study desk for source-identified network models."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.aeg_case import AegCase, DEMO_CASES, MAX_UPLOAD_BYTES, UPLOAD_EXTENSIONS, load_demo, load_upload
from GNN.aeg_scenario import scenario_controls
from GNN.aeg_studies import StudyLimits, contingency_batch_limit
from GNN.aeg_workspace import Workspace
from GNN.network_drawing import network_figure

EQUIPMENT_GROUPS = {"gen": "Voltage-controlled generators", "sgen": "Fixed-power generators",
                    "ext_grid": "Reference sources", "shunt": "Shunts", "switch": "Switches", "load": "Loads"}


def table_label(key: str) -> str:
    """Label native equipment tables for engineers while preserving their original keys."""
    return EQUIPMENT_GROUPS.get(key, key)


@st.cache_resource(show_spinner=False, max_entries=6)
def public_case(case_id: str) -> AegCase:
    """Cache immutable public sources; each session owns its edits and solve results."""
    return load_demo(case_id)


def case_picker() -> Workspace | None:
    """Load a working case only on selection or explicit upload activation."""
    with st.sidebar:
        st.header("Study case")
        source = st.radio("Case source", ["Public library", "Upload a case"], horizontal=True)
        if source == "Public library":
            names = list(DEMO_CASES)
            if "aeg_entry_case" not in st.session_state:
                requested = st.query_params.get("case", "ieee14")
                st.session_state.aeg_entry_case = requested if requested in DEMO_CASES else "ieee14"
                try:
                    bus = int(st.query_params.get("bus", ""))
                except ValueError:
                    bus = None
                st.session_state.aeg_entry_bus = bus if requested in DEMO_CASES else None
            initial = st.session_state.aeg_entry_case
            selected = st.selectbox("Network model", names, index=names.index(initial), format_func=DEMO_CASES.get)
            key = ("demo", selected)
            if st.session_state.get("aeg_source") != key:
                previous = st.session_state.get("aeg_workspace")
                if previous and previous.edits:
                    st.caption(f"Opening {DEMO_CASES[selected]} will replace {len(previous.edits)} current working changes.")
                    if not st.button("Open selected case"):
                        return previous
                with st.spinner("Loading source equipment…"):
                    workspace = Workspace(public_case(selected))
                    entry_bus = st.session_state.pop("aeg_entry_bus", None)
                    if entry_bus is not None and entry_bus in set(workspace.case.buses.bus_id):
                        workspace.execute("focus_bus", bus_id=entry_bus)
                        workspace.execute("grow")
                        workspace.view_history.clear()
                    st.session_state.aeg_workspace = workspace
                st.session_state.aeg_source = key
        else:
            uploaded = st.file_uploader("Power-flow case", type=list(UPLOAD_EXTENSIONS),
                                        help="Files are processed on this Streamlit server. Use a private instance for controlled data.")
            st.caption("Editable inputs include supported MATPOWER, PSS®E RAW, PSLF EPC and the qualified February 2018 "
                       "PowerWorld AUX case. The case limit is 8 MiB, including after gzip decompression. "
                       "For additional vendor inspection and replay, open the [Case workbench](./Case_workbench).")
            if uploaded is None:
                return None
            if not 0 < uploaded.size <= MAX_UPLOAD_BYTES:
                raise ValueError("Supply a nonempty power-flow case of up to 8 MiB.")
            payload = uploaded.getvalue()
            key = ("upload", uploaded.name, hashlib.sha256(payload).hexdigest())
            if st.session_state.get("aeg_source") != key:
                if not st.button("Open uploaded case", type="primary"):
                    return None
                with st.spinner("Validating case file…"):
                    st.session_state.aeg_workspace = Workspace(load_upload(uploaded.name, payload))
                st.session_state.aeg_source = key
        return st.session_state.aeg_workspace


def invoke(ws: Workspace, action: str, *, refresh: bool = True, **params: object) -> None:
    """Apply a GUI action then refresh every view to the same state."""
    try:
        with st.spinner("Running AC study…" if action.startswith("run_") else "Updating working view…"):
            message = ws.execute(action, **params)
    except (ValueError, KeyError, RuntimeError) as exc:
        st.error(str(exc))
        return
    st.toast(message)
    if refresh:
        st.rerun()


def study_controls(ws: Workspace) -> None:
    """Configure the working criteria and run independent contingencies from the sidebar."""
    with st.sidebar:
        st.divider()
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
        if st.button("Run AC power flow", type="primary", use_container_width=True):
            invoke(ws, "run_ac", refresh=False)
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
        if ws.edits:
            with st.expander(f"Working changes ({len(ws.edits)})"):
                st.dataframe(pd.DataFrame(ws.edits.items(), columns=["Equipment ID", "In service / closed"]),
                             hide_index=True, use_container_width=True)
                if st.button("Undo last change"):
                    invoke(ws, "undo_edit", refresh=False)


def equipment_picker(ws: Workspace, *, key: str) -> str | None:
    """Search source IDs, terminal bus IDs, equipment names and types."""
    inventory = ws.case.equipment
    groups = {"Buses": inventory.pp_table.eq("bus"), "Branches": inventory.equipment_id.isin(ws.case.branches.branch_id)}
    for table in inventory.pp_table.unique():
        mask = inventory.pp_table.eq(table)
        if table != "bus" and not groups["Branches"][mask].all():
            groups[str(table)] = mask
    row = st.columns([1, 3])
    group = row[0].selectbox("Equipment group", list(groups), format_func=table_label, key=key + "_group")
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
    return row[1].selectbox("Find equipment by ID, name or terminal", options,
                            index=options.index(focused) if focused in labels else 0, format_func=labels.get,
                            key=key + "_id")


def network_view(ws: Workspace) -> None:
    """Navigate the full inventory, switch between one-line and sourced geographic views."""
    key = f"aeg_diagram_{ws.case.source_sha256}"
    selected = equipment_picker(ws, key=key)
    buttons = st.columns(5)
    # Resolve navigation before drawing the controls. This preserves the selected
    # atlas mode across a change of extent and updates the back button immediately.
    for col, label, action, params, disabled in (
        (buttons[0], "Open one-line", "focus", {"equipment_id": selected}, selected is None),
        (buttons[1], "Add to view", "append", {"equipment_id": selected}, selected is None),
        (buttons[2], "Grow one hop", "grow", {}, False),
        (buttons[3], "Previous view", "shrink", {}, not ws.view_history),
        (buttons[4], "Whole case", "all", {}, False),
    ):
        col.button(label, disabled=disabled, use_container_width=True, on_click=ws.execute, args=(action,), kwargs=params)
    buses, branches = ws.diagram()
    geo = buses[["lon", "lat"]].notna().all().all()
    cols = st.columns([2, 2, 3])
    views = ["One-line", "Geographic atlas"] if geo else ["One-line"]
    geographic = cols[0].radio("Drawing", views, horizontal=True, key=key + "_mode") == "Geographic atlas"
    labels = cols[1].checkbox("Bus and overload labels", value=len(buses) <= 100, key=key + f"_labels_{len(buses) <= 100}")
    cols[2].caption(f"{len(buses):,} of {len(ws.case.buses):,} buses · {len(branches):,} branches in view  \n"
                    f"{ws.selected_report or 'Source topology · unsolved'}")
    if not geo:
        st.caption("The selected case provides a schematic layout. Geographic coordinates are unavailable for this view.")
    fig = network_figure(buses, branches, center_bus=ws.focus_bus, focused_branch=ws.focus_branch,
                         geographic=geographic, labels=labels, selectable=True)
    chart = st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False},
                            on_select="rerun", selection_mode="points", key=key + "_plot")
    point = next((p.get("customdata") for p in reversed(chart.selection.points)
                  if isinstance(p.get("customdata"), str)), None)
    if point and (point in set(buses.equipment_id) or point in set(branches.branch_id)):
        active = ws.active(point)
        st.write(f"Selected on drawing · **{point}** · {'In service' if active else 'Out of service'} in working case")
        controls = st.columns(4)
        if controls[0].button("Center here", use_container_width=True):
            invoke(ws, "focus", equipment_id=point)
        if controls[1].button("Grow here", use_container_width=True):
            invoke(ws, "grow_at", equipment_id=point)
        if controls[2].button("Take out of service" if active else "Place in service", use_container_width=True):
            invoke(ws, "set_service", equipment_id=point, in_service=not active)
        if controls[3].button("Study this outage", disabled=not active, use_container_width=True):
            invoke(ws, "run_contingencies", outages=[point])
    if ws.report:
        st.caption("Blue buses are below the applied voltage band. Red buses are above it. Orange circuits exceed the thermal limit. Hover over an element to inspect its result.")
    if geographic:
        st.caption("Lines connect their mapped terminals wherever the source provides no geographic route.")
    with st.expander(f"Equipment at bus {ws.focus_bus}"):
        items = ws.case.equipment
        attached = items[items.bus_id.eq(ws.focus_bus).fillna(False)
                         | items.from_bus.eq(ws.focus_bus).fillna(False)
                         | items.to_bus.eq(ws.focus_bus).fillna(False)].copy()
        attached["working_in_service"] = attached.equipment_id.map(ws.edits).astype("boolean").fillna(attached.in_service)
        columns = ["equipment_id", "kind", "name", "from_bus", "to_bus", "working_in_service"]
        st.dataframe(attached[columns], hide_index=True, use_container_width=True)


def inventory_view(ws: Workspace) -> None:
    """Present searchable source records and service controls, including terminal switches."""
    key = f"aeg_inventory_{ws.case.source_sha256}"
    inventory = ws.case.equipment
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
    if cols[0].button("Open on diagram", use_container_width=True):
        st.session_state.aeg_pending_section = "One-line & atlas"
        invoke(ws, "focus", equipment_id=selected)
    if cols[1].button(("Open switch" if active else "Close switch") if is_switch else
                      ("Take out of service" if active else "Place in service"), use_container_width=True):
        invoke(ws, "set_service", equipment_id=selected, in_service=not active)
    if cols[2].button("Undo last service edit", disabled=not ws.edit_history, use_container_width=True):
        invoke(ws, "undo_edit")
    st.caption("Switch service flags give the open/closed position. A closed switch or in-service element can still be de-energized.")


def results_view(ws: Workspace) -> None:
    """Show study coverage, all device measurements and machine-readable outputs."""
    from GNN.aeg_sweep import show_sweep
    show_sweep(ws)
    report = ws.report
    if not report:
        st.info("Run AC power flow, select sidebar contingencies, or open a full outage result from the sweep.")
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
                                working_edits=json.dumps(report["edits"]), limits=json.dumps(limits))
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
    st.set_page_config(page_title="AEGLab · Network studies", layout="wide")
    st.title("AEGLab")
    ws = case_picker()
    if ws is None:
        st.info("Choose a public model or open a power-flow case in the sidebar.")
        return
    study_controls(ws)
    scenario_controls(ws)
    st.subheader(ws.case.name)
    st.caption(f"{len(ws.case.buses):,} buses · {len(ws.case.branches):,} branches · {len(ws.case.equipment):,} equipment records · {len(ws.edits)} working changes")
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
    section = st.radio("Workspace", ["One-line & atlas", "Equipment", "Study results", "Stability & EMT", "Study assistant"],
                       horizontal=True, label_visibility="collapsed", key="aeg_section")
    st.session_state.aeg_last_section = section
    if section == "One-line & atlas":
        network_view(ws)
    elif section == "Equipment":
        inventory_view(ws)
    elif section == "Study results":
        results_view(ws)
    elif section == "Stability & EMT":
        from GNN.aeg_specialist import show_specialist_studies
        show_specialist_studies(ws.case)
    elif section == "Study assistant":
        from GNN.aeg_assistant import show_study_assistant
        show_study_assistant(ws.case, ws.execute)
    with st.expander("Source and study assumptions"):
        st.code(ws.case.source_sha256, language=None)
        for note in ws.case.notes:
            st.write(note)


try:
    main()
except (ValueError, OSError, ImportError) as error:
    st.error(f"The requested case or analysis could not be opened. {error}")
