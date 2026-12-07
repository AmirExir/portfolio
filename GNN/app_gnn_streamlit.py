"""AEGLab entry point with one study desktop and stable URLs for existing projects."""
from pathlib import Path
import sys

import streamlit as st
from streamlit.navigation.page import StreamlitPage

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from GNN.aeg_navigation import LEGACY, enter_route


def desktop_page(path: str = "") -> None:
    """Render the active case and consume the requested legacy study route once."""
    from GNN.aeg_desktop import show_desktop
    enter_route(path)
    show_desktop()


def route(path: str) -> StreamlitPage:
    """Register one stable public URL with its original casing."""
    def display() -> None:
        desktop_page(path)
    return st.Page(display, title=path.replace("_", " "), url_path=path)


st.set_page_config(page_title="AEGLab · Advanced Engineering Graph Lab", page_icon=":material/hub:",
                   layout="wide", initial_sidebar_state="collapsed")
pages = [st.Page(desktop_page, title="AEGLab", default=True), route("AEGLab"), *(route(name) for name in LEGACY)]
st.navigation(pages, position="hidden").run()
