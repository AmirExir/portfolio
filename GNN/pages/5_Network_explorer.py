"""Explore the sources and results of a public GNN screen."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.aeg_routing import run_compatibility_page


def standalone() -> None:
    """Open this study when its script is run directly."""
    from GNN.network_explorer_ui import show_network

    st.set_page_config(page_title="Network explorer · Power Grid GNN", layout="wide")
    st.title("Network explorer")
    st.page_link(st.Page(Path(__file__).with_name("7_AEGLab.py")), label="Open AEGLab · switch equipment and run a study")
    st.write("Find a bus, circuit or screened violation on the electrical one-line. Choose Geographic map to see station locations where the case supplies them.")
    try:
        show_network()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
        st.error(f"Could not display this network. {exc}")


run_compatibility_page(__file__, standalone)
