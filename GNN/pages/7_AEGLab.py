"""Direct entry for the AEGLab engineering desktop."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from GNN.aeg_desktop import show_desktop
from GNN.aeg_navigation import enter_route

st.set_page_config(page_title="AEGLab · Advanced Engineering Graph Lab", layout="wide", initial_sidebar_state="collapsed")
enter_route("AEGLab")
show_desktop()
