"""Direct entry for the AEGLab engineering desktop."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from GNN.aeg_desktop import show_desktop

st.set_page_config(page_title="AEGLab · Advanced Engineering Graph Lab", layout="wide", initial_sidebar_state="collapsed")
show_desktop()
