"""Standalone compatibility entry for Saved study reports."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from GNN.aeg_routing import run_compatibility_page


def standalone() -> None:
    """Open this study when its script is run directly."""
    from GNN.saved_studies_ui import show_saved_studies

    st.set_page_config(page_title="Saved study reports · AEGLab", layout="wide")
    show_saved_studies()


run_compatibility_page(__file__, standalone)
