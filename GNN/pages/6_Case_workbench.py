"""Standalone compatibility entry for Vendor case inspector."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from GNN.vendor_cases_ui import show_vendor_cases

st.set_page_config(page_title="Vendor case inspector · AEGLab", layout="wide")
show_vendor_cases()
