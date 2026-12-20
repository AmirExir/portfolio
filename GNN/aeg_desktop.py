"""Case-centered application shell for network, graph learning and engineering studies."""
from __future__ import annotations

import streamlit as st

from .aeg_file_menu import activate_demo, initial_case, open_case_button, save_menu
from .aeg_help_ui import help_button
from .aeg_navigation import study_navigation, view_navigation
from .aeg_network_desk import bus_view, inventory_view, invoke, network_view
from .aeg_power_flow_ui import results_view
from .aeg_shell import desk_style, document_title, study_readouts
from .aeg_workspace import Workspace


def _select_report(ws: Workspace) -> None:
    if len(ws.reports) < 2:
        return
    options = list(ws.reports)
    selected = ws.selected_report if ws.selected_report in options else options[0]
    key = "aeg_selected_report"
    if st.session_state.get("aeg_prior_selection") != selected or st.session_state.get(key) not in options:
        st.session_state[key] = selected
        st.session_state.aeg_prior_selection = selected
    choice = st.selectbox("Displayed study", options, key=key,
                          help="Use this solved operating point for the one-line, meter readings and AC result tables.")
    if choice != selected:
        ws.selected_report = choice
        st.session_state.aeg_prior_selection = choice
        st.rerun()


def _case_toolbar(ws: Workspace, area: str, section: str) -> None:
    with st.container(key="aeg_commands"):
        single_solve = area == "Network" and section != "Interconnection"
        if single_solve:
            file_open, save, views, solve, help_col = st.columns([1.22, .83, 3.9, 1.53, .73], vertical_alignment="center", gap="small")
        else:
            file_open, save, views, help_col = st.columns([1.22, .83, 5.43, .73], vertical_alignment="center", gap="small")
        with file_open:
            open_case_button("Interconnection" if section == "Interconnection" else "Steady state" if area == "Network" else None)
        with save.popover("Save As", icon=":material/save:", use_container_width=True,
                          help="Prepare a new file from the working case and its edits. Available formats depend on the source."):
            save_menu(ws)
        with views:
            view_navigation(area)
        if single_solve and solve.button("Run AC power flow", type="primary", icon=":material/play_arrow:",
                                             use_container_width=True, help="Solve the current working base with pandapower on the CPU. "
                                             "Inspect bus voltages, branch flows and rating checks in AC results."):
            invoke(ws, "run_ac", refresh=False)
        with help_col:
            help_button(section if section in {"Vendor cases", "Interconnection"} else
                        {"Network": "Steady state", "Project": "Start here"}.get(area, area))


def _project(ws: Workspace, section: str) -> None:
    if section == "Model files":
        from .aeg_models_ui import model_files_view
        model_files_view(st.session_state.get("aeg_model_set"), ws.case)
        from .aeg_scenario import scenario_controls
        scenario_controls(ws)
        with st.expander("Source and study assumptions"):
            st.code(ws.case.source_sha256, language=None)
            for note in ws.case.notes:
                st.write(note)
    elif section == "Study assistant":
        from .aeg_assistant import show_study_assistant
        show_study_assistant(ws.case, ws.execute)
    elif section == "Network explorer":
        from .network_explorer_ui import show_network
        show_network()
    else:
        from .vendor_cases_ui import show_vendor_cases
        show_vendor_cases()


def _graph(ws: Workspace, section: str) -> None:
    if section == "Training and topology":
        from .training_studio import render_training
        render_training()
    elif section == "Benchmarks":
        from .study_overview import show_benchmark
        show_benchmark()
    elif section == "Saved reports":
        from .saved_studies_ui import show_saved_studies
        show_saved_studies()
    else:
        from .aeg_gnn_ui import render_gnn
        def open_feeder(case_id: str) -> None:
            activate_demo(case_id)
            st.session_state.aeg_pending_section = "GNN screening"
            st.rerun()
        if ws.change_count:
            st.caption("Save As keeps a copy of working edits before opening a different feeder.")
        render_gnn(ws, open_demo=open_feeder)


def show_desktop() -> None:
    """Render one application with session-owned case state and study-specific outputs."""
    desk_style()
    try:
        initial_case()
        ws = st.session_state.aeg_workspace
        native = st.session_state.get("aeg_native_document")
        if native is not None:
            from .aeg_native_desk import native_desk
            native_desk(native)
            return
        masthead = st.container()
        area, section = study_navigation()
        _case_toolbar(ws, area, section)
        active_ac = area == "Network" and section != "Interconnection"
        if active_ac:
            _select_report(ws)
        with masthead:
            document_title(ws.case.name,
                           f"{len(ws.case.buses):,} buses · {len(ws.case.branches):,} branches · {ws.case.net.sn_mva:g} MVA base",
                           ws.change_count, status=(ws.report["status"] if ws.report else "Unsolved") if active_ac else "",
                           scenario=(ws.selected_report or "Working case") if active_ac else ("Background AC case" if area in {"Dynamics", "EMT", "Short circuit"} else "Network case"))
        if section == "Interconnection":
            from .aeg_interconnection_ui import interconnection_view
            from .aeg_study_desk import criteria_controls
            criteria_controls(ws)
            interconnection_view(ws)
        elif area == "Network":
            study_readouts(ws)
            {"One-line & atlas": network_view, "Equipment": inventory_view,
             "Bus view": bus_view, "Study results": results_view}[section](ws)
            from .aeg_study_desk import criteria_controls
            criteria_controls(ws)
            if ws.change_count:
                with st.expander(f"Working changes ({ws.change_count})"):
                    if ws.edits:
                        st.json(ws.edits)
                    if ws.names:
                        st.json(ws.names)
                    if ws.parameters:
                        st.json(ws.parameters)
                    st.button("Undo last change", disabled=not ws.edit_history, on_click=invoke,
                              args=(ws, "undo_edit"), kwargs={"refresh": False})
            with st.expander("Power-flow log and study assumptions"):
                st.caption("AC power flow · pandapower Newton–Raphson · CPU")
                if ws.report:
                    st.write(ws.execute("results"))
                st.text("\n".join(st.session_state.aeg_output))
                for note in ws.case.notes:
                    st.write(note)
        elif area == "Graph learning":
            _graph(ws, section)
        elif area == "Project":
            _project(ws, section)
        else:
            from .aeg_study_desk import study_workspace
            study_workspace(ws, section)
    except (ValueError, OSError, ImportError) as exc:
        st.error(f"Could not open the selected case or study. {exc}")
