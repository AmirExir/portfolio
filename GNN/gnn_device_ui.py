"""Interactive runtime controls shared by graph prediction screens."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .gnn_device import available_devices


def device_picker(key: str) -> str:
    """Prefer a detected GPU and keep the selected backend scoped to this screen."""
    devices = available_devices()
    default = next(iter(devices))
    if len(devices) == 1:
        st.caption("GNN compute device · CPU")
        return default
    return st.radio("GNN compute device", tuple(devices), format_func=devices.get,
                    key=key, horizontal=True,
                    help="PyTorch runs graph inference on this device. Feature preparation and AC verification use the CPU.")


def show_run_device(rows: pd.DataFrame) -> None:
    """Display the execution backend recorded by the predictor for this exact run."""
    if "gnn_device" in rows:
        device = str(rows.gnn_device.iloc[0])
        label = available_devices().get(device.split(":")[0], device)
        st.caption(f"Inference device · {label} ({device})")
