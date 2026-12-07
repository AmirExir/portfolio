"""Feeder screening, also available within AEGLab."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.aeg_routing import run_compatibility_page


def standalone() -> None:
    """Open this study when its script is run directly."""
    from GNN.feeder_screen_ui import render_feeder

    st.set_page_config(page_title="Feeder screening", layout="wide")
    render_feeder()


run_compatibility_page(__file__, standalone)
