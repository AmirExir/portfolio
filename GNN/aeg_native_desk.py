"""Show case-appropriate commands, attachments and study tools for open vendor documents."""
from __future__ import annotations

import streamlit as st

from .aeg_file_menu import open_case_button
from .aeg_help_ui import help_button
from .aeg_model_set import ModelSet
from .aeg_modern_ui import ModernDocument, edit_modern_loads, save_modern_menu
from .aeg_open_study import NetlistDocument
from .aeg_pscad_file import ProjectDocument
from .aeg_shell import document_title


def native_desk(doc: object) -> None:
    """Route the active document without showing results of the background AC case."""
    modern = isinstance(doc, ModernDocument)
    project = isinstance(doc, ProjectDocument)
    netlist = isinstance(doc, NetlistDocument)
    bundle = isinstance(doc, ModelSet)
    aspen = not (modern or project or netlist or bundle)
    group = st.session_state.get("aeg_model_set")
    if modern:
        description = f"PSS®E revision {doc.report['revision']} · source inventory"
        topic = "PSS®E"
    elif bundle:
        description = f"{doc.family} · {len(doc.records)} model files"
        topic = doc.family
    elif aspen:
        description = "ASPEN OneLiner · fault studies"
        topic = "ASPEN OneLiner"
    else:
        description = "PSCAD project" if project else "RLC circuit · electromagnetic transients"
        topic = "PSCAD" if project else "EMT"
    dirty = len(getattr(doc, "edits", {}))
    document_title(doc.filename, description, dirty)
    with st.container(key="aeg_toolbar"):
        buttons = st.columns([1, 1, 1.3, 1, 1.5, .75], gap="small")
        with buttons[0]:
            open_case_button()
        if modern or project:
            with buttons[1].popover("Save As", icon=":material/save:", use_container_width=True):
                if modern:
                    save_modern_menu(doc)
                else:
                    from .aeg_pscad_ui import project_save_controls
                    project_save_controls(doc)
        if modern:
            with buttons[2].popover("Edit loads", icon=":material/edit:", use_container_width=True):
                edit_modern_loads(doc)
        elif project:
            if buttons[2].button("EMT execution", icon=":material/play_arrow:", use_container_width=True):
                st.session_state.aeg_native_files_open = "emt"
        if group is not None and not bundle:
            if buttons[3].button("Model files", icon=":material/folder_copy:", use_container_width=True):
                st.session_state.aeg_native_files_open = True
        if buttons[4].button("Return to network case", disabled=bool(dirty or (group and group.edits)),
                             help="Open case can replace an edited project."):
            st.session_state.pop("aeg_native_document", None)
            st.session_state.pop("aeg_native_files_open", None)
            st.session_state.aeg_model_set = st.session_state.pop("aeg_background_model_set", None)
            st.rerun()
        with buttons[5]:
            help_button("Vendor cases" if st.session_state.get("aeg_native_files_open") == "vendor" else topic)
    mode = st.session_state.get("aeg_native_files_open")
    if mode == "vendor" or (not bundle and mode and group is not None):
        if st.button("Back to document", icon=":material/arrow_back:"):
            st.session_state.aeg_native_files_open = False
            st.rerun()
    if mode == "vendor":
        from .vendor_cases_ui import show_vendor_cases
        show_vendor_cases()
    elif mode == "emt" and project:
        engine = st.radio("EMT engine", ["Native PSCAD", "Free RLC circuit"], horizontal=True)
        if engine == "Native PSCAD":
            from .aeg_specialist import show_emt
            show_emt(doc, group=group)
        else:
            from .aeg_free_emt import show_free_emt
            st.caption("This independent study takes a circuit netlist. The PSCAD project remains open.")
            show_free_emt()
    elif bundle or (mode and group is not None):
        from .aeg_models_ui import model_files_view
        model_files_view(doc if bundle else group)
    elif modern:
        from .aeg_psse_inventory import render_inventory
        if doc.edits:
            st.caption(f"{len(doc.edits)} load records changed. The inventory below shows the original source. "
                       "Download the working copy and open it in PSS®E for a new solution.")
        render_inventory(doc.report)
    elif project:
        from .aeg_pscad_ui import project_view
        project_view(doc)
    elif netlist:
        from .aeg_free_emt import show_free_emt
        show_free_emt((doc.filename, doc.source))
    elif aspen:
        from .aeg_fault_ui import render_aspen
        render_aspen(doc)
