"""Integrated network spreadsheet, electrical drawing and bus detail for a single study case."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from .aeg_interactive import equipment_drawing, equipment_sheet
from .aeg_property_ui import properties_button, show_requested_properties
from .aeg_meter_ui import meter_caption, meter_controls
from .aeg_network_tables import bus_terminals, matching_records, network_sheet, spreadsheet_csv
from .aeg_workspace import Workspace
from .grid_atlas_style import PUBLIC_ATLAS_URL
from .network_drawing import network_figure
from .one_line_meters import MeterLayers

if TYPE_CHECKING:
    from .aeg_gnn import WorkingScreen


EQUIPMENT_GROUPS = {"gen": "Voltage-controlled generators", "sgen": "Fixed-power generators",
                    "ext_grid": "Reference sources", "shunt": "Shunts", "switch": "Switches", "load": "Loads"}

LABELS = {"equipment_id": "Equipment ID", "bus_id": "Bus", "name": "Name", "kind": "Type",
          "nominal_kv": "Base kV", "voltage_status": "Voltage check", "connection_status": "Connection",
          "thermal_status": "Thermal check", "rating_type": "Rating period", "rating_basis": "Rating basis",
          "working_in_service": "Working service / closed", "source_in_service": "Source service / closed",
          "from_bus": "From bus", "to_bus": "To bus", "remote_bus": "Remote bus", "terminal": "Local terminal",
          "source_device_id": "Device ID", "circuit_id": "Circuit", "source_row": "Source row"}
NUMBERS = {
    "vm_pu": ("V (pu)", "%.4f"), "angle_degree": ("Angle (°)", "%.2f"), "voltage_kv": ("V (kV)", "%.3f"),
    "p_from_mw": ("From MW", "%.2f"), "q_from_mvar": ("From Mvar", "%.2f"),
    "p_to_mw": ("To MW", "%.2f"), "q_to_mvar": ("To Mvar", "%.2f"), "loading_percent": ("Loading (%)", "%.1f"),
    "terminal_mw": ("At bus (MW)", "%.3f"), "terminal_mvar": ("At bus (Mvar)", "%.3f"),
    "rating_mva": ("Rating (MVA)", "%.2f"), "rating_ka": ("Current rating (kA)", "%.3f"),
    "source_rating_mva": ("Source nominal / continuous (MVA)", "%.2f"), "emergency_rating_mva": ("Source emergency (MVA)", "%.2f"),
    "solved_p_mw": ("Injection (MW)", "%.3f"), "solved_q_mvar": ("Injection (Mvar)", "%.3f"),
    "p_mw": ("Input (MW)", "%.3f"), "q_mvar": ("Input (Mvar)", "%.3f"),
    "GNN voltage (pu)": ("GNN V (pu)", "%.4f"), "GNN loading (%)": ("GNN load (%)", "%.2f"),
}
BUS_FIELDS = ["bus_id", "name", "nominal_kv", "vm_pu", "voltage_kv", "angle_degree", "voltage_status"]
BRANCH_FIELDS = ["equipment_id", "from_bus", "to_bus", "kind", "p_from_mw", "q_from_mvar", "p_to_mw",
                 "q_to_mvar", "loading_percent", "thermal_status", "connection_status", "rating_type", "rating_basis",
                 "rating_mva", "rating_ka"]


def invoke(ws: Workspace, action: str, *, refresh: bool = True, **params: object) -> None:
    """Apply a GUI action and refresh the active view with the updated workspace."""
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


def _source_key(ws: Workspace) -> str:
    return f"{ws.case.source_sha256}_{st.session_state.get('aeg_file_revision', 0)}"


def _matching_screen(ws: Workspace) -> WorkingScreen | None:
    screen = st.session_state.get("aeg_gnn_result")
    if screen is None or (ws.report and ws.report.get("outage")):
        return None
    from .aeg_gnn import working_id
    meta = screen.metadata
    config = st.session_state.get("aeg_gnn_configuration")
    if (isinstance(config, tuple) and len(config) == 5 and meta.get("case_id") == ws.case.case_id
            and meta.get("source_sha256") == ws.case.source_sha256 and meta.get("working_case_sha256") == working_id(ws)
            and config[0] == meta["working_case_sha256"] and config[1] == meta["target"] and config[-1] == meta["model_sha256"]):
        return screen
    return None


def _add_predictions(frame: pd.DataFrame, group: str, screen: WorkingScreen | None) -> str | None:
    if screen is None:
        return None
    target = screen.metadata["target"]
    if (group, target) not in {("Buses", "voltage"), ("Branches", "thermal")}:
        return None
    col = "GNN voltage (pu)" if target == "voltage" else "GNN loading (%)"
    keys = frame["equipment_id" if group == "Buses" else "branch_id"]
    frame[col] = keys.map(screen.rows.set_index("equipment_id", verify_integrity=True).gnn_estimate)
    return col


def _heading(title: str, detail: str = "", *, help_text: str | None = None) -> None:
    markup = f'<div class="aeg-sheet-title"><strong>{escape(title)}</strong> <small>{escape(detail)}</small></div>'
    if help_text:
        st.markdown(markup, unsafe_allow_html=True, help=help_text)
    else:
        st.html(markup)


def _go(ws: Workspace, equipment_id: str, section: str, *, neighbors: bool = False) -> None:
    ws.execute("focus", equipment_id=equipment_id)
    if neighbors:
        ws.execute("grow")
    st.session_state.aeg_pending_section = section


def _open_table(ws: Workspace, group: str, query: str) -> None:
    st.session_state.aeg_catalog_request = (_source_key(ws), group, query)
    st.session_state.aeg_pending_section = "Equipment"


def _sheet_row(data: pd.DataFrame, fields: list[str], default: str | None, key: str, height: int) -> str | None:
    labels = {**LABELS, **{k: label for k, (label, _) in NUMBERS.items()}}
    decimals = {k: int(fmt[2:-1]) for k, (_, fmt) in NUMBERS.items()}
    return equipment_sheet(data, fields, labels, decimals, default, key, height)


def _compact_sheet(ws: Workspace, key: str, screen: WorkingScreen | None, branches: pd.DataFrame) -> None:
    _heading("Network explorer", help_text="Double-click a row or press Enter to open equipment properties.")
    with st.container(horizontal=True, vertical_alignment="center", key="aeg_explorer_scope"):
        group = st.radio("Network data table", ["Buses", "Branches"], horizontal=True,
                         label_visibility="collapsed", key=key+"_type")
        local = st.toggle("In view", key=key+"_local",
                          help="Limit this list to the drawing's buses or circuits, including offline records.")
    buses = group == "Buses"
    query = st.text_input("Find in network data", placeholder="Find bus, circuit or name",
                          label_visibility="collapsed", key=key+"_find")
    data = network_sheet(ws, group)
    total = len(data)
    if local:
        visible = data.bus_id.isin(ws.visible) if buses else data.equipment_id.isin(branches.branch_id)
        data = data.loc[visible].copy()
    prediction = _add_predictions(data, group, screen)
    data = matching_records(data, query)
    st.caption(f"{len(data):,} of {total:,} {group.lower()}")
    cols = (["bus_id", "name", "nominal_kv", "vm_pu", "angle_degree", "voltage_kv"] if buses
            else ["from_bus", "to_bus", "equipment_id", "loading_percent"])
    if prediction:
        cols.insert(cols.index("vm_pu") + 1 if buses else cols.index("loading_percent") + 1, prediction)
    default = f"bus:{ws.focus_bus}" if buses else ws.focus_branch
    selected = _sheet_row(data, cols, default, key + f"_grid_{group}_{local}_{query}", 288)
    if selected:
        rec = data.loc[data.equipment_id.eq(selected)].iloc[0]
        display = str(rec["name"]) if buses else f"{int(rec.from_bus)} → {int(rec.to_bus)}"
        st.html(f'<div class="aeg-selected"><strong>{escape(selected)}</strong> · {escape(display)}</div>')
        with st.container(horizontal=True, gap="small", key="aeg_explorer_actions"):
            st.button("Open one-line", icon=":material/schema:", key=key+"_open_diagram",
                      help="Center the drawing on this equipment. Selecting a bus also shows its first neighbors.",
                      on_click=_go, args=(ws, selected, "One-line & atlas"), kwargs={"neighbors": buses})
            st.button("Add to view", icon=":material/add:", key=key+"_append",
                      help="Add this equipment to the current drawing and retain the existing selection of buses.",
                      on_click=ws.execute, args=("append",), kwargs={"equipment_id": selected})
            st.button("Bus view", icon=":material/account_tree:", key=key+"_open_bus",
                      help="Inspect the selected bus or the starting terminal of the selected circuit.",
                      on_click=_go, args=(ws, selected, "Bus view"))
            properties_button(selected, key+"_row_props")
    else:
        st.caption("No matching source records.")
    st.button("Full equipment tables", icon=":material/table_chart:", key=key+"_expand",
              on_click=_open_table, args=(ws, group, query))


def _drawing(ws: Workspace, key: str, items: pd.DataFrame, screen: WorkingScreen | None,
             buses: pd.DataFrame, branches: pd.DataFrame) -> None:
    geo = buses[["lon", "lat"]].notna().all().all()
    _heading("Network drawing", f"Focus bus {ws.focus_bus} · {len(buses):,} buses · {len(branches):,} circuits",
             help_text="Double-click a bus, circuit or device to edit its properties. A single click selects it. Run AC power flow to update the readings.")
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="aeg_extent"):
        if geo:
            geographic = st.radio("Drawing", ["One-line", "Geographic atlas"], horizontal=True,
                                  label_visibility="collapsed", key=key+"_mode") == "Geographic atlas"
        else:
            geographic = False
        st.button("Grow one hop", icon=":material/hub:", on_click=ws.execute, args=("grow",),
                  help="Extend the drawing to buses directly connected to those already in view.")
        st.button("Whole case", on_click=ws.execute, args=("all",), help="Draw every bus and circuit in the source case.")
        st.button("Previous view", disabled=not ws.view_history, on_click=ws.execute, args=("shrink",),
                  help="Return to the prior extent of the drawing.")
    _add_predictions(buses, "Buses", screen)
    _add_predictions(branches, "Branches", screen)
    target = screen.metadata["target"] if screen else None
    layers = meter_controls(len(buses), gnn_target=target)
    preference_key = key + f"_numbers_{len(buses) <= 100}"
    labels = st.session_state.get(preference_key, len(buses) <= 100)
    fig = network_figure(buses, branches, center_bus=ws.focus_bus, focused_branch=ws.focus_branch,
                         geographic=geographic, labels=labels, selectable=True, equipment=items, meters=layers)
    visible = items.bus_id.isin(buses.bus_id) | items.equipment_id.isin(branches.branch_id)
    visible |= items.pp_table.eq("switch") & items.from_bus.isin(buses.bus_id) & items.to_bus.isin(buses.bus_id)
    point = equipment_drawing(fig, set(items.loc[visible, "equipment_id"]), key+"_plot")
    if point:
        st.caption(f"Drawing selection · {point}")
        active = ws.active(point)
        with st.container(horizontal=True, gap="small"):
            properties_button(point, key+"_plot_props")
            st.button("Center here", on_click=ws.execute, args=("focus",), kwargs={"equipment_id": point})
            st.button("Grow here", on_click=ws.execute, args=("grow_at",), kwargs={"equipment_id": point})
            st.button("Inspect bus", on_click=_go, args=(ws, point, "Bus view"))
            if st.button("Take out of service" if active else "Place in service"):
                invoke(ws, "set_service", equipment_id=point, in_service=not active)
            if st.button("Study this outage", disabled=not active):
                invoke(ws, "run_contingencies", outages=[point])
    st.caption(meter_caption(ws, branches, layers))
    if layers.gnn:
        st.caption(f"GNN {target} estimates · {screen.metadata['checkpoint']} · inference on {screen.metadata['gnn_device']}.")
    with st.expander("Drawing options and legend"):
        st.checkbox("Bus numbers", value=len(buses) <= 100, key=preference_key)
        if geographic:
            st.caption("Mapped routes follow source coordinates. Unmapped routes join terminal locations.")
            st.markdown(f"[Open the North American Public Grid Atlas]({PUBLIC_ATLAS_URL})")
        st.caption("Low voltage · blue　 High voltage · red　 Thermal overload · orange")


def network_view(ws: Workspace) -> None:
    """Open the full-case spreadsheet alongside the switchable one-line and geographic drawing."""
    key = f"aeg_diagram_{_source_key(ws)}"
    screen = _matching_screen(ws)
    items = ws.working_equipment(include_readings=True)
    items["working_in_service"] = items.in_service
    if ws.report and ws.report["outage"]:
        items.loc[items.equipment_id.eq(ws.report["outage"]), "working_in_service"] = False
    buses, branches = ws.diagram()
    with st.container(key="aeg_network"):
        records, canvas = st.columns([1, 1.95], gap="medium")
        with records:
            _compact_sheet(ws, key, screen, branches)
        with canvas:
            _drawing(ws, key, items, screen, buses, branches)
    show_requested_properties(ws)


def inventory_view(ws: Workspace) -> None:
    """Display the complete bus, circuit or device sheet with source-keyed editing and drawing commands."""
    key = "aeg_inventory_" + _source_key(ws)
    inventory = ws.case.equipment
    other = inventory[~inventory.equipment_id.isin(ws.case.branches.branch_id) & inventory.pp_table.ne("bus")]
    req = st.session_state.pop("aeg_catalog_request", None)
    if req and req[0] == _source_key(ws):
        st.session_state[key+"_table"], st.session_state[key+"_filter"] = req[1:]
    a, b = st.columns([1, 2])
    group = a.selectbox("Equipment table", ["Buses", "Branches", *sorted(other.pp_table.unique())],
                       format_func=lambda v: EQUIPMENT_GROUPS.get(v, v), key=key+"_table")
    query = b.text_input("Filter IDs, names or terminal buses", key=key+"_filter")
    data = network_sheet(ws, group)
    prediction = _add_predictions(data, group, _matching_screen(ws))
    data = matching_records(data, query)
    if group == "Buses":
        fields = BUS_FIELDS
    elif group == "Branches":
        fields = BRANCH_FIELDS
    else:
        fields = ["equipment_id", "name", "bus_id", "from_bus", "to_bus", "p_mw", "q_mvar", "solved_p_mw", "solved_q_mvar"]
    fields = list(dict.fromkeys([*fields, *([prediction] if prediction else []), "working_in_service", "source_in_service", *data.columns]))
    _heading(EQUIPMENT_GROUPS.get(group, group), f"{len(data):,} records · {ws.selected_report or 'Unsolved working case'}")
    default = ws.focus_branch if group == "Branches" else f"bus:{ws.focus_bus}"
    uid = _sheet_row(data, fields, default, key+f"_{group}_{query}", 340)
    if not uid:
        return
    active = ws.active(uid)
    st.caption(f"{uid} · {'Closed' if active else 'Open'}" if group == "switch" else
               f"{uid} · {'In service' if active else 'Out of service'} in the working case")
    with st.container(horizontal=True, gap="small"):
        properties_button(uid, key+"_table_props")
        st.button("Open on diagram", icon=":material/schema:", on_click=_go, args=(ws, uid, "One-line & atlas"),
                  kwargs={"neighbors": group == "Buses"})
        st.button("Open bus view", icon=":material/account_tree:", on_click=_go, args=(ws, uid, "Bus view"))
        if group == "Branches":
            terminal = int(data.loc[data.equipment_id.eq(uid), "to_bus"].iloc[0])
            st.button("View to bus", on_click=_go, args=(ws, f"bus:{terminal}", "Bus view"))
        label = ("Open switch" if active else "Close switch") if group == "switch" else (
            "Take out of service" if active else "Place in service")
        if st.button(label):
            invoke(ws, "set_service", equipment_id=uid, in_service=not active)
        if st.button("Undo last edit", disabled=not ws.edit_history):
            invoke(ws, "undo_edit")
    show_requested_properties(ws)
    if group == "Branches":
        st.caption("Positive terminal MW and Mvar enter the circuit. The rating basis identifies MVA, line current "
                   "or transformer utilization for each loading percentage.")
    elif group == "switch":
        st.caption("The service flag represents the switch position. Energization depends on the connected network.")
    if st.checkbox("Prepare filtered table for download", key=key+"_prepare_csv",
                   help="Export all matching rows with source IDs, working-case fingerprint and study identity."):
        from .aeg_gnn import working_id

        report = ws.report or {}
        export = data.assign(case_id=ws.case.case_id, source_sha256=ws.case.source_sha256,
                             working_case_sha256=working_id(ws), study=ws.selected_report or "Unsolved",
                             solved_utc=report.get("created_utc"), solver_version=report.get("solver", {}).get("version"))
        st.download_button("Download equipment CSV", spreadsheet_csv(export),
                           file_name=f"{ws.case.case_id}-{group.lower()}.csv", mime="text/csv", on_click="ignore")


def bus_view(ws: Workspace) -> None:
    """Inspect a bus and its terminals, local signed flows and connected device injections."""
    key = "aeg_bus_view_" + _source_key(ws)
    all_buses = network_sheet(ws, "Buses").set_index("bus_id", drop=False)
    selector_key = key + "_id"
    # The drawing and row commands set focus before this view mounts. A selector change sets it in the callback.
    st.session_state[selector_key] = ws.focus_bus
    names = all_buses.name.to_dict()

    def change_focus() -> None:
        ws.execute("focus_bus", bus_id=st.session_state[selector_key])

    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        bus = st.selectbox("Inspect bus", list(names), format_func=lambda n: f"{n} · {names[n]}", key=selector_key,
                           on_change=change_focus, width=260)
        properties_button(f"bus:{bus}", key+"_bus_props")
        st.button("Open local one-line", icon=":material/schema:", on_click=_go,
                  args=(ws, f"bus:{bus}", "One-line & atlas"), kwargs={"neighbors": True})
    row = all_buses.loc[bus]
    _heading(f"Bus {bus} · {row['name']}", ws.selected_report or "Unsolved working case")
    cols = st.columns(4)
    cols[0].metric("Nominal voltage", f"{row.nominal_kv:g} kV")
    for col, label, field, fmt, unit in [(cols[1], "Bus voltage", "voltage_kv", ".3f", "kV"),
                                        (cols[2], "Voltage magnitude", "vm_pu", ".4f", "pu"),
                                        (cols[3], "Voltage angle", "angle_degree", ".2f", "°")]:
        v = row[field]
        col.metric(label, f"{v:{fmt}} {unit}" if pd.notna(v) else "—")
    assessment = row.voltage_status if pd.notna(row.voltage_status) else "Unsolved"
    st.caption(f"{assessment} · {'In service' if row.working_in_service else 'Out of service'} in the working case")
    devices = ws.working_equipment(include_readings=True)
    directly_attached = devices.bus_id.eq(bus) | (devices.pp_table.eq("switch") & (devices.from_bus.eq(bus) | devices.to_bus.eq(bus)))
    devices = devices[directly_attached & devices.pp_table.ne("bus") & ~devices.equipment_id.isin(ws.case.branches.branch_id)].copy()
    devices["working_in_service"] = devices.in_service
    schematic, ledger = st.columns([1.05, 1], gap="medium")
    with schematic:
        local_buses, local_branches = ws.bus_diagram(int(bus))
        _heading("Bus connections", f"{len(local_buses)-1} neighboring buses")
        symbols = devices
        if ws.report and ws.report["outage"]:
            symbols = devices.assign(working_in_service=devices.working_in_service & devices.equipment_id.ne(ws.report["outage"]))
        fig = network_figure(local_buses, local_branches, center_bus=int(bus), focused_branch=ws.focus_branch,
                             geographic=False, labels=True, selectable=True, equipment=symbols, meters=MeterLayers(voltage=True, thermal=True))
        symbol_ids = set(symbols.equipment_id) | set(local_buses.equipment_id) | set(local_branches.branch_id)
        selected = equipment_drawing(fig, symbol_ids, key+f"_schematic_{bus}")
        if selected:
            properties_button(selected, key+"_symbol_props")
    with ledger:
        terminals = bus_terminals(network_sheet(ws, "Branches"), int(bus))
        _heading("Connected circuits", f"{len(terminals)} terminals")
        if len(terminals):
            uid = _sheet_row(terminals, list(terminals), ws.focus_branch, key+f"_terminals_{bus}", min(275, 40+35*len(terminals)))
            remote = int(terminals.loc[terminals.equipment_id.eq(uid)].iloc[0].remote_bus)
            with st.container(horizontal=True, gap="small"):
                st.button(f"Inspect bus {remote}", on_click=_go, args=(ws, f"bus:{remote}", "Bus view"))
                st.button("Open circuit on diagram", on_click=_go, args=(ws, uid, "One-line & atlas"))
            st.caption("Terminal MW and Mvar are positive from this bus into the circuit.")
        else:
            st.caption("No two-terminal circuits at this bus.")
        _heading("Attached devices", f"{len(devices)} records")
        if len(devices):
            fields = ["equipment_id", "kind", "solved_p_mw", "solved_q_mvar", "working_in_service", "name"]
            uid = _sheet_row(devices, fields, None, key+f"_devices_{bus}", min(240, 40+35*len(devices)))
            group = str(devices.loc[devices.equipment_id.eq(uid), "pp_table"].iloc[0])
            properties_button(uid, key+"_device_props")
            st.button("Open device record", on_click=_open_table, args=(ws, group, uid))
            st.caption("Positive device MW and Mvar inject into this bus.")
    show_requested_properties(ws)
