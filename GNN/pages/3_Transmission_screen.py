"""Transmission voltage screening, also available within AEGLab."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.transmission_voltage_ui import render_voltage

st.set_page_config(page_title="Transmission voltage screening", layout="wide")
render_voltage()
