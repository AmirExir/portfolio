"""The working-equipment properties dialog for AEGLab's web workspace."""
from __future__ import annotations

from math import hypot

import pandas as pd
import streamlit as st

from .aeg_parameters import PROPERTY_LABELS, load_q_from_pf
from .aeg_workspace import Workspace


def properties_button(equipment_id: str, key: str) -> None:
    """Offer the same editor to keyboard and touch users as a double-click."""
    if st.button("Properties", key=key, icon=":material/tune:",
                 help="Inspect the source record and edit the working equipment properties."):
        st.session_state.aeg_property_request = equipment_id


def _close_properties() -> None:
    st.session_state.pop("aeg_active_properties", None)


@st.dialog("Equipment properties", width="large", on_dismiss=_close_properties)
def _properties(ws: Workspace, uid: str) -> None:
    item = ws.case.equipment.loc[ws.case.equipment.equipment_id.eq(uid)].iloc[0]
    current = ws.property_values(uid)
    st.subheader(f"{item['kind']} · {uid}")
    terminals = [f"{key.replace('_', ' ')} {int(item[key])}" for key in ("bus_id", "from_bus", "to_bus")
                 if pd.notna(item.get(key))]
    st.caption(" · ".join([ws.case.name, *terminals]))
    has_pf = item.pp_table == "load" and {"p_mw", "q_mvar"} <= current.keys()
    key = f"aeg_props_{ws.case.source_sha256}_{uid}_"
    pf = has_pf and st.radio("Specify load demand using", ["MW and Mvar", "MW and power factor"],
                             horizontal=True, key=key+"mode") == "MW and power factor"
    if item.pp_table in {"gen", "sgen", "ext_grid"}:
        st.caption("Capability limits are checked against the solution. Changing a limit does not dispatch the generator.")
    with st.form(key+"form"):
        name = st.text_input("Working name", value=current["name"], max_chars=120,
                             help="The equipment ID and terminal bus numbers continue to identify this same source record.")
        service = st.checkbox("Closed" if item.pp_table == "switch" else "In service", value=current["in_service"])
        fields = [k for k in current if k not in ("name", "in_service") and not (pf and k == "q_mvar")]
        cols = st.columns(2)
        vals = {k: cols[i % 2].number_input(PROPERTY_LABELS[k], value=current[k], format="%.8f",
                                             placeholder="Unspecified", key=key+k)
                for i, k in enumerate(fields)}
        if pf:
            p, q = current["p_mw"], current["q_mvar"]
            magnitude = abs(p)/hypot(p, q) if p > 0 else 1.0
            factor = st.number_input("Load power factor (magnitude)", min_value=0.000001, max_value=1.0,
                                     value=max(0.000001, min(1.0, magnitude)), format="%.6f")
            direction = st.radio("Reactive demand", ["Lagging", "Leading"], index=int(q < 0), horizontal=True)
        apply, cancel = st.columns(2)
        save = apply.form_submit_button("Apply changes", type="primary", use_container_width=True)
        close = cancel.form_submit_button("Cancel", use_container_width=True)
    if close:
        _close_properties()
        st.rerun()
    if save:
        try:
            if pf:
                vals["q_mvar"] = load_q_from_pf(vals["p_mw"], factor, direction.lower())
            changed = {k: v for k, v in vals.items() if v != current[k]}
            ws.update_properties(uid, name=name, in_service=service, values=changed)
        except (ValueError, KeyError) as exc:
            st.error(str(exc))
        else:
            _close_properties()
            st.session_state.aeg_output = [*st.session_state.get("aeg_output", []),
                                           f"Applied working properties for {uid}."][-20:]
            st.rerun()
    with st.expander("Source record"):
        source = {k: str(v) for k,v in item.items() if pd.api.types.is_scalar(v) and pd.notna(v)}
        st.table(pd.DataFrame(source.items(), columns=["Field", "Source value"]))


def show_requested_properties(ws: Workspace) -> None:
    """Open a request once and reject obsolete or unknown source identities."""
    scope = (ws.case.source_sha256, st.session_state.get("aeg_file_revision"), st.session_state.get("aeg_section"))
    request = st.session_state.pop("aeg_property_request", None)
    if isinstance(request, str) and ws.case.equipment.equipment_id.eq(request).any():
        st.session_state.aeg_active_properties = (scope, request)
    active = st.session_state.get("aeg_active_properties")
    if active and active[0] == scope:
        _properties(ws, active[1])
    elif active:
        _close_properties()
