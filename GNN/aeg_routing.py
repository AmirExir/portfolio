"""Run the same AEGLab desktop for a cold deep link and a registered Streamlit page."""
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from .aeg_navigation import enter_route

PROJECT = Path(__file__).resolve().parent
_ROUTING = ContextVar("aeg_routing", default=False)


def _desktop(path: str = "") -> None:
    from .aeg_desktop import show_desktop

    enter_route(path)
    show_desktop()


def run_application() -> None:
    """Register the real page scripts so direct links and page switches have one identity."""
    st.set_page_config(page_title="AEGLab · Advanced Engineering Graph Lab", page_icon=":material/hub:",
                       layout="wide", initial_sidebar_state="collapsed")
    pages = [st.Page(_desktop, title="AEGLab", default=True)]
    for script in sorted((PROJECT / "pages").glob("[0-9]*_*.py")):
        path = script.stem.split("_", 1)[1]
        pages.append(st.Page(script, title=path.replace("_", " "), url_path=path))
    selected = st.navigation(pages, position="hidden")
    token = _ROUTING.set(True)
    try:
        selected.run()
    finally:
        _ROUTING.reset(token)


def run_compatibility_page(script: str, standalone: Callable[[], None]) -> None:
    """Preserve individual script launches and route multipage sessions into AEGLab."""
    ctx = get_script_run_ctx()
    page = Path(script).resolve()
    if ctx is None or Path(ctx.main_script_path).resolve() == page:
        standalone()
    elif _ROUTING.get():
        _desktop(page.stem.split("_", 1)[1])
    else:
        # A cold deep link can run this file before this session's main launcher.
        run_application()
