"""Routing between case views and independent study tools inside one AEGLab session."""
from __future__ import annotations

import streamlit as st

AREAS = {
    "Network": ("One-line & atlas", "Equipment", "Bus view", "Study results", "Interconnection"),
    "Graph learning": ("GNN screening", "Training and topology", "Benchmarks", "Saved reports"),
    "Contingencies": ("Contingencies",),
    "Dynamics": ("Dynamics",),
    "EMT": ("EMT",),
    "Short circuit": ("Short circuit",),
    "Project": ("Model files", "Study assistant", "Network explorer", "Vendor cases"),
}
AREA_ICONS = {"Network": "account_tree", "Graph learning": "hub", "Contingencies": "alt_route",
              "Dynamics": "monitoring", "EMT": "ssid_chart", "Short circuit": "bolt", "Project": "folder_copy"}
VIEW_LABELS = {"One-line & atlas": "One-line / atlas", "Equipment": "Network data", "Study results": "AC results",
               "GNN screening": "Screen a network", "Training and topology": "Train a model",
               "Study assistant": "Assistant", "Network explorer": "Archived network explorer"}
VIEW_ICONS = {"One-line & atlas": "schema", "Equipment": "table_chart", "Bus view": "my_location",
              "Study results": "analytics", "Interconnection": "electrical_services"}
STUDY_LINKS = {"network": "One-line & atlas", "data": "Equipment", "bus": "Bus view", "results": "Study results",
               "gnn": "GNN screening", "training": "Training and topology", "benchmarks": "Benchmarks",
               "contingencies": "Contingencies", "dynamics": "Dynamics", "emt": "EMT", "fault": "Short circuit",
               "files": "Model files", "assistant": "Study assistant", "interconnection": "Interconnection"}
LEGACY = {"Feeder_screen": ("GNN screening", "Feeder dispatch"),
          "Transmission_screen": ("GNN screening", "Transmission voltage"),
          "Transmission_thermal": ("GNN screening", "Transmission thermal"),
          "Study_results": ("Saved reports", None), "Network_explorer": ("Network explorer", None),
          "Case_workbench": ("Vendor cases", None)}
GRAPH_LINKS = {"feeder": "Feeder dispatch", "tx-voltage": "Transmission voltage",
               "tx-thermal": "Transmission thermal", "tx-thermal-residual": "Transmission thermal"}


def enter_route(path: str) -> None:
    """Consume a public URL once so ordinary widget reruns preserve the engineer's view."""
    study = st.query_params.get("study", "")
    signature = (path, study)
    if st.session_state.get("aeg_route") == signature:
        return
    st.session_state.aeg_route = signature
    if path in LEGACY:
        section, graph_screen = LEGACY[path]
    elif study in GRAPH_LINKS:
        section, graph_screen = "GNN screening", GRAPH_LINKS[study]
    else:
        section, graph_screen = STUDY_LINKS.get(study), None
    if section:
        st.session_state.aeg_pending_section = section
    if graph_screen:
        st.session_state.aeg_pending_graph_study = graph_screen


def _area_changed() -> None:
    area = st.session_state.aeg_work_area
    saved = st.session_state.get("aeg_previous_views", {})
    st.session_state.aeg_pending_section = saved.get(area, AREAS[area][0])


def _view_key(area: str) -> str:
    return "aeg_view_" + area.lower().replace(" ", "_")


def _view_changed(area: str) -> None:
    st.session_state.aeg_pending_section = st.session_state[_view_key(area)]


def study_navigation() -> tuple[str, str]:
    """Synchronize command, URL and user selections before rendering the study strip."""
    selected = st.session_state.pop("aeg_pending_section", st.session_state.get("aeg_section", "One-line & atlas"))
    if selected == "Stability & EMT":
        selected = "Dynamics"
    area = next((name for name, views in AREAS.items() if selected in views), "Network")
    if selected not in AREAS[area]:
        selected = AREAS[area][0]
    st.session_state.aeg_section = selected
    st.session_state.aeg_last_section = selected
    st.session_state.setdefault("aeg_previous_views", {})[area] = selected
    if st.session_state.get("aeg_work_area") != area:
        st.session_state.aeg_work_area = area
    if st.session_state.get(_view_key(area)) != selected:
        st.session_state[_view_key(area)] = selected
    with st.container(key="aeg_nav"):
        st.radio("Study workspace", list(AREAS), key="aeg_work_area", on_change=_area_changed,
                 format_func=lambda v: f":material/{AREA_ICONS[v]}: {'Steady state' if v == 'Network' else v}",
                 horizontal=True, label_visibility="collapsed")
    return area, selected


def view_navigation(area: str) -> None:
    """Offer only the document views that belong to the current study."""
    options = AREAS[area]
    if len(options) < 2:
        return
    def label(item: str) -> str:
        title = VIEW_LABELS.get(item, item)
        return f":material/{VIEW_ICONS[item]}: {title}" if item in VIEW_ICONS else title
    with st.container(key="aeg_views"):
        st.radio(f"{area} view", options, key=_view_key(area), on_change=_view_changed, args=(area,),
                 format_func=label, horizontal=True, label_visibility="collapsed")
