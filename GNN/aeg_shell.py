"""Shared presentation for AEGLab's document title, command bar and docked panels."""
from html import escape
import streamlit as st


def desk_style() -> None:
    """Fit the engineering workbench and preserve Streamlit's native keyboard controls."""
    st.html("""<style>
    .stMainBlockContainer{padding-top:3.65rem;padding-bottom:2rem;max-width:1720px}
    .stMainBlockContainer [data-testid=stVerticalBlock]{gap:.55rem}
    .aeg-heading{display:flex;align-items:center;flex-wrap:wrap;gap:.55rem 1.1rem;
       border-bottom:1px solid rgba(127,142,155,.4);padding:.05rem 0 .55rem;margin:0}
    .aeg-heading h1{font:700 1.48rem/1.2 system-ui,sans-serif;letter-spacing:-.045em;color:inherit;padding:0}
    .aeg-doc{border-left:3px solid #23958b;padding-left:.75rem;font-size:1.05rem;font-weight:600}
    .aeg-state{margin-left:auto;font-size:.80rem;opacity:.78}
    .st-key-aeg_toolbar{padding:.35rem 0 .5rem;border-bottom:1px solid rgba(127,142,155,.35)}
    .st-key-aeg_toolbar button p,.st-key-aeg_network button p{font-size:.84rem;line-height:1.12}
    .st-key-aeg_toolbar button{min-height:2.35rem}
    .st-key-aeg_network{border:1px solid rgba(127,142,155,.4);border-radius:.45rem;overflow:hidden}
    .st-key-aeg_network > div{padding:.25rem .5rem}
    .st-key-aeg_network [data-testid=stCaptionContainer] p{font-size:.76rem;letter-spacing:.035em}
    .st-key-aeg_network hr{margin:.35rem 0}
    .st-key-aeg_output{padding:.55rem .85rem;border-left:3px solid #23958b;background:rgba(100,130,145,.07)}
    @media(min-width:741px){.st-key-aeg_network [data-testid=stHorizontalBlock] > [data-testid=stColumn]:first-child{
      min-width:0} .stMainBlockContainer{padding-left:2rem;padding-right:2rem}}
    @media(max-width:740px){.stMainBlockContainer{padding-left:.8rem;padding-right:.8rem}
      .st-key-aeg_toolbar [data-testid=stHorizontalBlock]{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.2rem}
      .st-key-aeg_toolbar [data-testid=stColumn]{width:100%;min-width:0}
      .st-key-aeg_toolbar button{padding:.22rem}
      .aeg-state{margin-left:0;width:100%}
      .st-key-aeg_network > div > [data-testid=stHorizontalBlock] > [data-testid=stColumn]:nth-child(2){order:-1}}
    </style>""")


def document_title(name: str, inventory: str, changes: int) -> None:
    """Identify the source actually open in the active document."""
    status = f" · {changes} working change{'s' if changes != 1 else ''}" if changes else ""
    st.html(f'<div class="aeg-heading"><h1>AEGLab</h1><span class="aeg-doc">{escape(name)}</span>'
            f'<span class="aeg-state">{escape(inventory + status)}</span></div>')
