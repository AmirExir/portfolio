"""Equipment selection controls shared by the network sheet and electrical drawing."""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from pathlib import Path

import pandas as pd
import plotly
from plotly.graph_objects import Figure
import streamlit as st
from streamlit.components.v1 import declare_component

# Serve the Plotly distribution already installed with the app. No CDN or additional JS build is required.
_plotly_assets = declare_component("plotly_assets", path=Path(plotly.__file__).parent / "package_data")
_control = declare_component("equipment", path=Path(__file__).with_name("equipment_component"))


def _selection(event: object, available: Collection[str], key: str, default: str | None = None) -> str | None:
    if not isinstance(event, dict):
        return default
    uid = event.get("equipment")
    if not isinstance(uid, str) or uid not in available:
        return default
    token = event.get("event")
    if event.get("action") == "properties" and isinstance(token, str):
        handled = st.session_state.get("aeg_handled_property_events", {})
        if handled.get(key) != token:
            st.session_state.aeg_handled_property_events = {**dict(list(handled.items())[-16:]), key: token}
            st.session_state.aeg_property_request = uid
    return uid


def equipment_sheet(data: pd.DataFrame, fields: list[str], labels: Mapping[str, str],
                    decimals: Mapping[str, int], default: str | None, key: str, height: int) -> str | None:
    """Render a sortable, paged equipment register with stable row IDs and double-click editing."""
    fields = [field for field in fields if field in data]
    identifiers = data.equipment_id.astype(str).tolist()
    default = default if default in identifiers else next(iter(identifiers), None)
    event = _control(mode="sheet", frame=data[fields].to_json(orient="split", index=False, double_precision=15),
                     ids=identifiers, headers=[labels.get(f, f) for f in fields],
                     decimals=[decimals.get(f) for f in fields], selected=default, height=height, key=key)
    return _selection(event, identifiers, key, default)


def equipment_drawing(figure: Figure, available: Collection[str], key: str, *,
                      on_pick: Callable[[str, str], None] | None = None) -> str | None:
    """Render the engineering figure with point selection and double-click equipment inspection."""
    def picked() -> None:
        received = st.session_state.get(key)
        if (isinstance(received, dict) and isinstance(received.get("equipment"), str)
                and received["equipment"] in available and received.get("action") in {"select", "properties"}):
            on_pick(received["equipment"], received["action"])

    event = _control(mode="drawing", figure=figure.to_json(), library=_plotly_assets.name,
                     height=int(figure.layout.height or 465), key=key, on_change=picked if on_pick else None)
    return None if on_pick else _selection(event, available, key)
