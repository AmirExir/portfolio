"""Standalone compatibility entry for Vendor case inspector."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from GNN.aeg_routing import run_compatibility_page


def standalone() -> None:
    """Open this study when its script is run directly."""
    from GNN.aeg_desktop import show_desktop
    from GNN.aeg_navigation import enter_route

    st.set_page_config(page_title="Vendor case inspector · AEGLab", layout="wide")
    enter_route("Case_workbench")
    show_desktop()


run_compatibility_page(__file__, standalone)
