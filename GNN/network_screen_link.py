"""Navigation from a completed screen to its exact network configuration."""
from pathlib import Path

import streamlit as st


SEED_HELP = ("The seed initializes the random-number generator. The same case, study profile, seed and "
             "scenario index repeat the same synthetic operating point in this version. Different study "
             "profiles can draw different inputs from the same numbers.")


def inspect_screen(case: str, kind: str, seed: int, index: int, *, embedded: bool = False) -> None:
    """Open the exact scored network inline in AEGLab or via the standalone explorer."""
    st.session_state["network_last_screen"] = (case, kind, int(seed), int(index))
    if embedded:
        if st.toggle("Show screened network", key=f"aeg_screen_map_{kind}"):
            from .network_explorer_ui import show_network
            try:
                show_network(screen_only=True)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
                st.error(f"Cannot draw the screened case. {exc}")
        return
    explorer = Path(__file__).resolve().parent / "pages" / "5_Network_explorer.py"
    st.page_link(st.Page(explorer), label="Inspect this network")
