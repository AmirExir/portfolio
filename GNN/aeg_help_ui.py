"""In-application navigation for the versioned AEGLab study and file guide."""
from __future__ import annotations

from pathlib import Path
import re

import streamlit as st


GUIDE = Path(__file__).with_name("AEGLAB_HELP.md")


def guide_topics(markdown: str) -> dict[str, str]:
    """Index level-two topics, keeping file headings and instructions together."""
    sections = re.split(r"^## ([^\n]+)\n", markdown, flags=re.MULTILINE)[1:]
    contents = {title.strip(): body.strip() for title, body in zip(sections[::2], sections[1::2], strict=True)}
    if not contents or len(contents) != len(sections) // 2 or not all(contents.values()):
        raise ValueError("The study guide needs unique topics with instructions.")
    return contents


def _close_help() -> None:
    st.session_state.pop("aeg_help_context", None)


@st.dialog("AEGLab Help", width="large", on_dismiss=_close_help)
def _help_dialog(topic: str) -> None:
    try:
        topics = guide_topics(GUIDE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the AEGLab study guide. {exc}")
        return
    names = list(topics)
    selected = st.selectbox("Help topic", names, index=names.index(topic) if topic in topics else 0,
                            key=f"aeg_help_topic_{topic}")
    st.markdown(topics[selected])
    if st.button("Close help", icon=":material/close:"):
        _close_help()
        st.rerun()


def help_button(topic: str) -> None:
    """Open help at the current study or vendor without changing the working case."""
    if topic == "Vendor cases":
        topic = st.session_state.get("aeg_vendor_family", "PSS®E")
    if st.button("Help", icon=":material/help_outline:", use_container_width=True,
                 help="Read instructions for the active study or select a file format."):
        # Reopening Help should start at the current study even after browsing other topics.
        st.session_state.pop(f"aeg_help_topic_{topic}", None)
        st.session_state.aeg_help_context = topic
    if st.session_state.get("aeg_help_context") == topic:
        _help_dialog(topic)
