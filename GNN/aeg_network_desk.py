"""Integrated network spreadsheet, electrical drawing and bus detail for a single study case."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from .aeg_meter_ui import meter_caption, meter_controls
from .aeg_network_tables import bus_terminals, matching_records, network_sheet
from .aeg_workspace import Workspace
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


def _sheet_config() -> dict:
    return {**LABELS, **{k: st.column_config.NumberColumn(label, format=fmt) for k, (label, fmt) in NUMBERS.items()}}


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


def _property_editor(ws: Workspace, uid: str, key: str) -> None:
    fields = ws.editable_values(uid)
    if not fields:
        return
    labels = {"p_mw": "Active power (MW)", "q_mvar": "Reactive power (Mvar)", "vm_pu": "Regulated voltage (pu)"}
    with st.form(key + repr(fields)):
        values = {name: st.number_input(labels[name], value=value, format="%.6f") for name, value in fields.items()}
        if st.form_submit_button("Apply setpoints"):
            invoke(ws, "set_parameters", equipment_id=uid, values=values)


def _sheet_row(data: pd.DataFrame, fields: list[str], default: str | None, key: str, height: int) -> str | None:
    # Retain source order and stable IDs through a text filter or a client-side sort.
    visible = [field for field in fields if field in data]
    grid = st.dataframe(data[visible], column_config=_sheet_config(), use_container_width=True,
                        hide_index=True, height=height, on_select="rerun", selection_mode="single-row", key=key)
    rows = grid.selection.rows
    if rows and 0 <= rows[0] < len(data):
        return str(data.iloc[rows[0]].equipment_id)
    if data.empty:
        return None
    return default if default is not None and data.equipment_id.eq(default).any() else str(data.iloc[0].equipment_id)


def _compact_sheet(ws: Workspace, key: str, screen: WorkingScreen | None) -> None:
    _heading("Network data", f"{len(ws.case.buses):,} buses · {len(ws.case.branches):,} circuits",
             help_text="Search the full case by bus or circuit identifier. Select a row to inspect its connections or open it on the one-line.")
    group = st.radio("Network data table", ["Buses", "Branches"], horizontal=True, label_visibility="collapsed", key=key+"_type")
    query = st.text_input("Find in network data", placeholder="Find bus, circuit or name", label_visibility="collapsed", key=key+"_find")
    data = network_sheet(ws, group)
    prediction = _add_predictions(data, group, screen)
    data = matching_records(data, query)
    buses = group == "Buses"
    cols = ["bus_id", "nominal_kv", "vm_pu", "angle_degree", "voltage_kv"] if buses else ["from_bus", "to_bus", "loading_percent", "equipment_id"]
    if prediction:
        cols.insert(3, prediction)
    default = f"bus:{ws.focus_bus}" if buses else ws.focus_branch
    selected = _sheet_row(data, cols, default, key + f"_grid_{group}_{query}", 272)
    if selected:
        rec = data.loc[data.equipment_id.eq(selected)].iloc[0]
        display = str(rec["name"]) if buses else f"{int(rec.from_bus)} → {int(rec.to_bus)}"
        st.caption(f"{selected} · {display}")
        with st.container(horizontal=True, gap="small"):
            st.button("Bus view", icon=":material/account_tree:", key=key+"_open_bus",
                      help="Inspect the selected bus or the starting terminal of the selected circuit.",
                      on_click=_go, args=(ws, selected, "Bus view"))
            st.button("Open one-line", icon=":material/schema:", key=key+"_open_diagram",
                      help="Center the drawing on this equipment. Selecting a bus also shows its first neighbors.",
                      on_click=_go, args=(ws, selected, "One-line & atlas"), kwargs={"neighbors": buses})
            st.button("Add to view", icon=":material/add:", key=key+"_append",
                      help="Add this equipment to the current drawing and retain the existing selection of buses.",
                      on_click=ws.execute, args=("append",), kwargs={"equipment_id": selected})
    else:
        st.caption("No matching source records.")
    st.button("Full equipment tables", icon=":material/table_chart:", key=key+"_expand",
              on_click=_open_table, args=(ws, group, query))


def _drawing(ws: Workspace, key: str, items: pd.DataFrame, screen: WorkingScreen | None) -> None:
    buses, branches = ws.diagram()
    geo = buses[["lon", "lat"]].notna().all().all()
    _heading("Network drawing", f"{len(buses):,} buses · {len(branches):,} circuits",
             help_text="Explore the visible portion of the network. Drawing controls change the view. Run AC power flow to update the electrical readings.")
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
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
    chart = st.plotly_chart(fig, use_container_width=True, theme=None, config={"scrollZoom": True, "displaylogo": False},
                            on_select="rerun", selection_mode="points", key=key+"_plot")
    point = next((p["customdata"] for p in reversed(chart.selection.points) if isinstance(p.get("customdata"), str)), None)
    visible = items.bus_id.isin(buses.bus_id) | items.equipment_id.isin(branches.branch_id)
    visible |= items.pp_table.eq("switch") & items.from_bus.isin(buses.bus_id) & items.to_bus.isin(buses.bus_id)
    if point and items.loc[visible, "equipment_id"].eq(point).any():
        st.caption(f"Drawing selection · {point}")
        active = ws.active(point)
        with st.container(horizontal=True, gap="small"):
            st.button("Center here", on_click=ws.execute, args=("focus",), kwargs={"equipment_id": point})
            st.button("Grow here", on_click=ws.execute, args=("grow_at",), kwargs={"equipment_id": point})
            st.button("Inspect bus", on_click=_go, args=(ws, point, "Bus view"))
            if st.button("Take out of service" if active else "Place in service"):
                invoke(ws, "set_service", equipment_id=point, in_service=not active)
            if st.button("Study this outage", disabled=not active):
                invoke(ws, "run_contingencies", outages=[point])
        with st.expander("Selected equipment properties"):
            _property_editor(ws, point, key + "_properties_" + point)
    st.caption(meter_caption(ws, branches, layers))
    if layers.gnn:
        st.caption(f"GNN {target} estimates · {screen.metadata['checkpoint']} · inference on {screen.metadata['gnn_device']}.")
    with st.expander("Drawing options and legend"):
        st.checkbox("Bus numbers", value=len(buses) <= 100, key=preference_key)
        if geographic:
            st.caption("Mapped routes follow source coordinates. Unmapped routes join terminal locations.")
        st.caption("Low voltage · blue　 High voltage · red　 Thermal overload · orange")


def network_view(ws: Workspace) -> None:
    """Open the full-case spreadsheet alongside the switchable one-line and geographic drawing."""
    key = f"aeg_diagram_{_source_key(ws)}"
    screen = _matching_screen(ws)
    items = ws.working_equipment(include_readings=True)
    items["working_in_service"] = items.equipment_id.map(ws.edits).astype("boolean").fillna(items.in_service)
    if ws.report and ws.report["outage"]:
        items.loc[items.equipment_id.eq(ws.report["outage"]), "working_in_service"] = False
    with st.container(key="aeg_network"):
        records, canvas = st.columns([1, 1.95], gap="medium")
        with records:
            _compact_sheet(ws, key, screen)
        with canvas:
            _drawing(ws, key, items, screen)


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
        if st.button("Undo last service edit", disabled=not ws.edit_history):
            invoke(ws, "undo_edit")
    _property_editor(ws, uid, key + uid)
    if group == "Branches":
        st.caption("Positive terminal MW and Mvar enter the circuit. The rating basis identifies MVA, line current "
                   "or transformer utilization for each loading percentage.")
    elif group == "switch":
        st.caption("The service flag represents the switch position. Energization depends on the connected network.")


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
    devices["working_in_service"] = devices.equipment_id.map(ws.edits).astype("boolean").fillna(devices.in_service)
    schematic, ledger = st.columns([1.05, 1], gap="medium")
    with schematic:
        local_buses, local_branches = ws.bus_diagram(int(bus))
        _heading("Bus connections", f"{len(local_buses)-1} neighboring buses")
        symbols = devices
        if ws.report and ws.report["outage"]:
            symbols = devices.assign(working_in_service=devices.working_in_service & devices.equipment_id.ne(ws.report["outage"]))
        fig = network_figure(local_buses, local_branches, center_bus=int(bus), focused_branch=ws.focus_branch,
                             geographic=False, labels=True, equipment=symbols, meters=MeterLayers(voltage=True, thermal=True))
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key+f"_schematic_{bus}",
                        config={"scrollZoom": True, "displaylogo": False})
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
            st.button("Open device record", on_click=_open_table, args=(ws, group, uid))
            st.caption("Positive device MW and Mvar inject into this bus.")
