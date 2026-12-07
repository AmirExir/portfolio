"""PSCAD project browser with source-position drawing and editable component literals."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .aeg_interactive import equipment_drawing
from .aeg_pscad_file import NUMBER, ProjectDocument, save_project


def project_save_controls(doc: ProjectDocument) -> None:
    """Produce a separately named file using the vendor writer."""
    name = st.text_input("Project copy name", value=f"{doc.name}_working", key=f"pscad_name_{doc.digest}")
    if st.button("Prepare native file"):
        try:
            filename, data = save_project(doc, name)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state.aeg_pscad_download = (doc.digest, tuple(doc.edits.items()), name, filename, data)
    ready = st.session_state.get("aeg_pscad_download")
    if ready and ready[:3] == (doc.digest, tuple(doc.edits.items()), name):
        st.download_button("Download project copy", ready[4], file_name=ready[3], mime="application/xml")
    if doc.filename.lower().endswith(".pslx"):
        st.caption("The library keeps its internal namespace. Its referencing projects and dependent libraries are separate files.")


def _parameter_editor(doc: ProjectDocument, sheet: str, row: dict, prefix: str) -> None:
    uid = row["id"]
    params = row["parameters"]
    editable = [k for k, v in params.items() if NUMBER.fullmatch(v)]
    if editable:
        field = st.selectbox("Numeric parameter", editable, key=f"{prefix}_{sheet}_{uid}_field")
        token = NUMBER.fullmatch(doc.edits.get((sheet, uid, field), params[field]))
        with st.form(f"{prefix}_{sheet}_{uid}_{field}"):
            value = st.text_input("Magnitude " + token[3].strip(), value=token[2])
            if st.form_submit_button("Apply parameter"):
                try:
                    doc.change(sheet, uid, field, value)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    _close_component()
                    st.rerun()
    if params:
        with st.expander("Component properties"):
            st.dataframe(pd.DataFrame([{"Parameter": k, "Value": doc.edits.get((sheet, uid, k), v)}
                                       for k, v in params.items()]), hide_index=True)


def _close_component() -> None:
    st.session_state.pop("aeg_pscad_properties", None)


@st.dialog("PSCAD component properties", on_dismiss=_close_component)
def _component_dialog(doc: ProjectDocument, sheet: str, row: dict) -> None:
    st.subheader(row["definition"])
    st.caption(f"{doc.filename} · {sheet} · instance {row['id']}")
    _parameter_editor(doc, sheet, row, "pscad_properties_" + doc.digest)
    if st.button("Close properties"):
        _close_component()
        st.rerun()


def project_view(doc: ProjectDocument) -> None:
    """Display actual canvas coordinates, wires, instance IDs and component parameter values."""
    st.subheader(doc.filename)
    st.caption(f"PSCAD {doc.version} · {len(doc.sheets)} schematic definitions · {len(doc.edits)} working changes")
    if not doc.sheets:
        st.info("This library contains no schematic definitions. Its definitions remain in the project copy.")
        return
    prefix = "pscad_" + doc.digest
    left, drawing = st.columns([1, 3], gap="medium")
    with left:
        st.markdown("**Project explorer**")
        names = list(doc.sheets)
        sheet = st.selectbox("Schematic", names, index=names.index("Main") if "Main" in names else 0, key=prefix+"_sheet")
        rows = doc.sheets[sheet]
        components = {r["id"]: r for r in rows}
        uid = None
        component_key = f"{prefix}_{sheet}_component"
        if components:
            uid = st.selectbox("Component", list(components), format_func=lambda i: f"{components[i]['definition']} · {i}",
                               key=component_key)
            _parameter_editor(doc, sheet, components[uid], prefix)
            if st.button("Component properties", icon=":material/tune:"):
                st.session_state.aeg_pscad_properties = (doc.digest, sheet, uid)
    with drawing:
        fig = go.Figure()
        wx, wy = [], []
        for r in rows:
            for x, y in r["vertices"]:
                wx.append(x)
                wy.append(y)
            if r["vertices"]:
                wx.append(None)
                wy.append(None)
        fig.add_scatter(x=wx, y=wy, mode="lines", line=dict(color="#718c9a"), hoverinfo="skip")
        symbols = [r for r in rows if not r["vertices"]]
        fig.add_scatter(x=[r["x"] for r in symbols], y=[r["y"] for r in symbols], mode="markers+text",
                        text=[escape(r["definition"].split(":")[-1]) for r in symbols], textposition="top center",
                        customdata=[str(r["id"]) for r in symbols], hovertemplate="%{text} · %{customdata}<extra></extra>",
                        marker=dict(symbol="square",size=10,color=["#df8d2e" if r["id"] == uid else "#207f9c" for r in symbols]))
        fig.update_layout(height=410, margin=dict(l=25,r=25,t=30,b=20), showlegend=False, dragmode="pan", clickmode="event+select")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
        plot_key = f"{prefix}_{sheet}_drawing"

        def select_component(uid_text: str, action: str) -> None:
            instance = int(uid_text)
            st.session_state[component_key] = instance
            if action == "properties":
                st.session_state.aeg_pscad_properties = (doc.digest, sheet, instance)

        equipment_drawing(fig, {str(i) for i in components}, plot_key, on_pick=select_component)
        st.caption("Double-click a component to open its parameters. Wires follow the stored project coordinates.")
    chosen = st.session_state.get("aeg_pscad_properties")
    if chosen and chosen[:2] == (doc.digest, sheet) and chosen[2] in components:
        _component_dialog(doc, sheet, components[chosen[2]])
    elif chosen:
        _close_component()
    with st.expander("Execution and source"):
        st.caption("Native EMT runs use a configured licensed PSCAD Windows host and its project libraries. "
                   "The project browser reads XML without compiling it.")
        st.code(doc.digest, language=None)
