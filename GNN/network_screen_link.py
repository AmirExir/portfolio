"""Navigation from a completed screen to its exact network configuration."""
from pathlib import Path

import streamlit as st


SEED_HELP = ("The seed initializes the random-number generator. The same case, study profile, seed and "
             "scenario index repeat the same synthetic operating point in this version. Different study "
             "profiles can draw different inputs from the same numbers.")


def inspect_screen(case: str, kind: str, seed: int, index: int) -> None:
    """Open the explorer with a reference to this session's completed study."""
    st.session_state["network_last_screen"] = (case, kind, int(seed), int(index))
    explorer = Path(__file__).resolve().parent / "pages" / "5_Network_explorer.py"
    st.page_link(st.Page(explorer), label="Inspect this network")
