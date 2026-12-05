"""Explore the public network in its base configuration or with a completed screen attached."""
from pathlib import Path
import hashlib
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.demo_assets import screen_directory
from GNN.network_explorer import NetworkModel, load_network, neighborhood
from GNN.network_plot import network_figure, screen_values


CASES = {"activsg2000": "ACTIVSg2000 · synthetic transmission system",
         "mv_oberrhein": "Oberrhein · 320-bus distribution feeder",
         "mv_oberrhein_mv": "Oberrhein · medium-voltage feeder",
         "cigre_mv": "CIGRE · medium-voltage feeder"}


@st.cache_data(show_spinner=False, max_entries=12)
def case_model(case: str, path: Path | None, source_hash: str | None, opening: int | None) -> NetworkModel:
    """Cache source topology and preserve the actual scenario opening when selected."""
    model = load_network(case, source_case=path, opened_branch_row=opening)
    if source_hash is not None and model.source_sha256 != source_hash:
        raise ValueError("The loaded case differs from the selected source file.")
    return model


def last_screen() -> tuple[tuple[str, str, int, int] | None, pd.DataFrame | None]:
    """Use session-owned result tables so changing a screen invalidates its old configuration."""
    context = st.session_state.get("network_last_screen")
    if context is None:
        return None, None
    _, kind, _, _ = context
    if kind == "transmission_voltage":
        rows = st.session_state.get("activs_screen_result")
    elif kind == "transmission_thermal":
        thermal = st.session_state.get("activs_thermal_screen")
        rows = thermal[1] if thermal else None
    else:
        rows = st.session_state.get("feeder_result")
    return (context, rows) if rows is not None and not rows.empty else (None, None)


def show_network() -> None:
    """Draw an interactive electrical neighborhood and its source-aligned equipment tables."""
    context, rows = last_screen()
    sources = list(CASES)
    if context is not None:
        sources.insert(0, "screen")

    def name(key: str) -> str:
        if key == "screen":
            return f"Last completed {context[1].replace('_', ' ')} screen · seed {context[2]}, index {context[3]}"
        return CASES[key]

    selected = st.selectbox("Network to inspect", sources, format_func=name)
    active = selected == "screen"
    case = context[0] if active else selected
    opening = None
    if active and context[1] == "transmission_voltage" and rows.condition.iloc[0] == "line-open":
        opened = rows.opened_matpower_branch_row_1based.unique()
        if len(opened) != 1 or pd.isna(opened[0]):
            raise ValueError("The selected line-opening screen lacks an unambiguous source branch row.")
        opening = int(opened[0])
    path = (screen_directory("ieee") / "case_ACTIVSg2000.m") if case == "activsg2000" else None
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path else None
    with st.spinner("Reading the source topology…"):
        model = case_model(case, path, source_hash, opening)
    counts = st.columns(3)
    counts[0].metric("Case buses", f"{len(model.buses):,}")
    counts[1].metric("Source branches", f"{len(model.branches):,}")
    counts[2].metric("Open or out of service", f"{(~model.branches.in_service).sum():,}")
    if active:
        key_col, attributes = screen_values(rows, context[1], model.source_sha256)
        source = model.buses if key_col == "bus_id" else model.branches
        if not attributes.index.isin(source[key_col]).all():
            raise ValueError("The screen contains equipment IDs missing from this case.")
        verification = (str(rows.verification_status.iloc[0]).replace("_", " ") if "verification_status" in rows else
                        ("accepted" if rows.ac_verified.eq(True).all() else "not requested"))
        st.caption(f"Study seed {context[2]} · scenario {context[3]} · AC verification: {verification}. "
                   "Screen decisions show GNN alerts on scored equipment. Accepted AC references identify false alerts and missed violations.")
        if opening:
            st.info(f"This study opened source MATPOWER branch row {opening}. Its terminals remain visible for inspection.")
    else:
        st.caption("Source configuration. Run a voltage or thermal screen and select Inspect this network to see its "
                   "exact study topology and equipment results.")

    extent = st.radio("Display extent", ["Bus neighborhood", "Whole network"], horizontal=True)
    focus_key = f"{case}-{opening}-{context if active else 'base'}"
    branch_ids = model.branches.branch_id.tolist()
    bus_ids = model.buses.bus_id.astype(int).tolist()
    selected_branch = None
    if extent == "Bus neighborhood":
        controls = st.columns([1, 2, 1])
        methods = ["Bus ID", "Branch ID"] + (["Screen result"] if active else [])
        index = 1 if opening else (2 if active else 0)
        by = controls[0].selectbox("Locate by", methods, index=index, key=f"by-{focus_key}")
        if by == "Screen result":
            priority = ["Missed violation", "Detected violation", "False alert", "GNN alert", "In range", "No GNN alert"]
            counts = attributes.Screen.value_counts()
            decision = controls[0].selectbox("Screen decision", [label for label in priority if label in counts],
                                             format_func=lambda label: f"{label} ({counts[label]:,})",
                                             key=f"decision-{focus_key}")
            equipment_ids = attributes.index[attributes.Screen == decision].tolist()
            by = "Bus ID" if key_col == "bus_id" else "Branch ID"
        else:
            equipment_ids = bus_ids if by == "Bus ID" else branch_ids
        if by == "Branch ID":
            indexed = model.branches.set_index("branch_id")
            default = equipment_ids.index(f"branch:{opening}") if f"branch:{opening}" in equipment_ids else 0
            selected_branch = controls[1].selectbox("Source branch", equipment_ids, index=default,
                                                    format_func=lambda k: f"{k} · {indexed.at[k,'from_bus']} → {indexed.at[k,'to_bus']}",
                                                    key=f"branch-{focus_key}")
            center = int(indexed.at[selected_branch, "from_bus"])
        else:
            named = model.buses.set_index("bus_id").name
            center = int(controls[1].selectbox("Center bus", equipment_ids, format_func=lambda k: f"{k} · {named.at[k]}",
                                               key=f"center-{focus_key}"))
        hops = controls[2].selectbox("Branch hops", [1, 2, 3], index=1)
        view = neighborhood(model, center, hops=hops, max_buses=80)
        st.caption(f"Displaying {len(view.buses):,} of {view.eligible_bus_count:,} buses within {hops} branch "
                   f"hop(s), and {len(view.branches):,} source branches. Open connections remain visible.")
    else:
        center = -1
        view = model
        st.caption("Displaying the complete source equipment inventory. Use a bus neighborhood for readable individual labels.")
    buses = view.buses.reset_index(drop=True)
    branches = view.branches.reset_index(drop=True)
    if active:
        if key_col == "bus_id":
            buses = buses.join(attributes, on=key_col, validate="one_to_one")
        else:
            branches = branches.join(attributes, on=key_col, validate="one_to_one")
    has_geo = buses[["lat", "lon"]].notna().all().all()
    if has_geo:
        style = st.radio("Diagram coordinates", ["Electrical one-line", "Geographic map"], horizontal=True)
    else:
        style = "Electrical one-line"
    geographic = style == "Geographic map"
    labels = st.checkbox("Show source bus IDs on diagram", value=len(buses) <= 20) if len(buses) <= 100 else False
    st.plotly_chart(network_figure(buses, branches, center_bus=center, focused_branch=selected_branch,
                                   geographic=geographic, labels=labels), use_container_width=True,
                    config={"scrollZoom": True, "displaylogo": False})
    st.caption("Hover over a bus or the middle of a branch for its source ID and electrical details. "
               "Branch orientation follows the source terminals. Red open circuits are disconnected from through power transfer.")
    if geographic:
        if "route_lonlat" in branches and branches.route_lonlat.notna().any():
            st.caption("Lines follow source routes where supplied. Other segments connect their source terminals.")
        else:
            st.caption("Map segments connect station locations. The source supplies endpoints only.")
        st.caption("Co-located buses can overlap on the map. The electrical one-line separates them. Basemap © OpenStreetMap contributors.")
    elif extent == "Bus neighborhood":
        st.caption("The one-line arranges buses by electrical connectivity. Diagram length and direction have no physical scale.")
    else:
        st.caption("The whole-network one-line uses normalized source drawing positions and separates co-located buses. "
                   "Lengths and directions have no physical scale.")
    st.caption(model.coordinate_note)
    bus_table, branch_table = st.tabs(["Buses in view", "Branches in view"])
    labels_by_col = {"bus_id": "Bus ID", "name": "Source name", "nominal_kv": "Nominal voltage (kV)",
                     "branch_id": "Branch ID", "from_bus": "From bus", "to_bus": "To bus", "kind": "Equipment",
                     "status": "Study status", "rating_mva": "Rate A (MVA)" if case == "activsg2000" else "Nominal capacity (MVA)",
                     "rating_ka": "Continuous ampacity (kA)", "station_id": "Station ID", "solver_element": "Solver element",
                     "route_source": "Map geometry"}
    bus_columns = ["bus_id", "name", "nominal_kv"]
    branch_columns = ["branch_id", "from_bus", "to_bus", "kind", "solver_element", "status", "rating_mva"]
    if "rating_ka" in branches and branches.rating_ka.notna().any():
        branch_columns.append("rating_ka")
    if "station_id" in buses and buses.station_id.notna().any():
        bus_columns.append("station_id")
    if geographic and "route_source" in branches:
        branch_columns.append("route_source")
    if active:
        (bus_columns if key_col == "bus_id" else branch_columns).extend(list(attributes))
    bus_table.dataframe(buses[bus_columns].rename(columns=labels_by_col), hide_index=True, use_container_width=True)
    branch_table.dataframe(branches[branch_columns].rename(columns=labels_by_col), hide_index=True, use_container_width=True)
    if case != "activsg2000":
        branch_table.caption("Line nominal capacity uses nominal kV and continuous ampacity with derating and parallel units. "
                             "The AC feeder thermal screen evaluates current loading.")
    if not view.switches.empty:
        with st.expander("Source switches in view"):
            st.dataframe(view.switches[["switch_id","bus_id","branch_id","closed"]].rename(columns={
                "switch_id": "Switch ID", "bus_id": "Bus ID", "branch_id": "Branch ID", "closed": "Closed"}),
                hide_index=True, use_container_width=True)
    with st.expander("Case identity"):
        st.text(f"{case}\nSource case SHA-256 {model.source_sha256}")
        if active:
            st.text(f"Screen checkpoint SHA-256 {rows.model_sha256.iloc[0]}")


st.set_page_config(page_title="Network explorer · Power Grid GNN", layout="wide")
st.title("Network explorer")
st.page_link(st.Page(Path(__file__).with_name("7_AEGLab.py")), label="Open AEGLab · switch equipment and run a study")
st.write("Find a bus, circuit or screened violation on the electrical one-line. Choose Geographic map to see station locations where the case supplies them.")
try:
    show_network()
except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
    st.error(f"Could not display this network. {exc}")
