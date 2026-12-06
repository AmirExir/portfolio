"""Present the available study commands for a native PSCAD or PSS/E exchange document."""
from __future__ import annotations

import streamlit as st

from .aeg_file_menu import open_menu
from .aeg_modern_ui import ModernDocument, edit_modern_loads, save_modern_menu
from .aeg_pscad_file import ProjectDocument
from .aeg_shell import document_title


def native_desk(doc: ProjectDocument | ModernDocument) -> None:
    """Keep file operations available while selecting the active document's engineering tools."""
    modern = isinstance(doc, ModernDocument)
    description = f"PSS®E revision {doc.report['revision']} · source inventory" if modern else "PSCAD project"
    document_title(doc.filename, description, len(doc.edits))
    with st.container(key="aeg_toolbar"):
        buttons = st.columns([1, 1, 2, 3], gap="small")
        with buttons[0].popover("Open case", icon=":material/folder_open:", use_container_width=True):
            open_menu()
        with buttons[1].popover("Save As", icon=":material/save:", use_container_width=True):
            if modern:
                save_modern_menu(doc)
            else:
                from .aeg_pscad_ui import project_save_controls
                project_save_controls(doc)
        if modern:
            with buttons[2].popover("Edit loads", icon=":material/edit:", use_container_width=True):
                edit_modern_loads(doc)
        else:
            from .aeg_specialist import show_emt
            with buttons[2].popover("EMT execution", icon=":material/play_arrow:", use_container_width=True):
                show_emt(doc)
        if buttons[3].button("Return to network case", disabled=bool(doc.edits),
                              help="Use Open case to replace a native document with unsaved edits."):
            st.session_state.pop("aeg_native_document")
            st.rerun()
    if modern:
        from .aeg_psse_inventory import render_inventory
        if doc.edits:
            st.caption(f"{len(doc.edits)} load records changed. The inventory below shows the original source. "
                       "Download the working copy and open it in PSS®E for a new solution.")
        render_inventory(doc.report)
    else:
        from .aeg_pscad_ui import project_view
        project_view(doc)
