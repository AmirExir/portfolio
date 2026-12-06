"""Document identity, study instruments and accessible workbench presentation for AEGLab."""
from html import escape
import streamlit as st
from .aeg_workspace import Workspace


def desk_style() -> None:
    """Lay out the document, command bar, navigation rail, readouts and network panes."""
    st.html("""<style>
    .stMainBlockContainer{padding-top:3.05rem;padding-bottom:2rem;max-width:1740px}
    .stMainBlockContainer [data-testid=stVerticalBlock]{gap:.48rem}
    .aeg-heading{display:flex;align-items:center;flex-wrap:wrap;gap:.35rem 1.5rem;
      padding:.85rem 1.15rem;background:#102b38;color:#f6fafb;border-radius:.5rem .5rem 0 0;border-left:4px solid #38c2a4}
    .aeg-heading h1{font:720 1.55rem/1.05 'Inter',system-ui,sans-serif;letter-spacing:-.06em;color:inherit;padding:0}
    .aeg-heading h1 span{color:#63ddc0}
    .aeg-doc{border-left:1px solid #56717a;padding-left:1.1rem;min-width:0}
    .aeg-doc strong,.aeg-doc small{display:block}.aeg-doc strong{font-size:1.10rem;line-height:1.22;overflow-wrap:anywhere}
    .aeg-doc small{color:#bbd0d6;margin-top:.15rem;font-size:.76rem;font-variant-numeric:tabular-nums}
    .aeg-state{margin-left:auto;display:flex;align-items:center;gap:.5rem;font-size:.79rem;flex-wrap:wrap}
    .aeg-status{border:1px solid #6f919b;border-radius:.32rem;padding:.2rem .5rem;color:#e6f1f5}
    .aeg-status.ok{color:#a4f0d1;border-color:#498778}.aeg-status.warn{color:#ffdc9c;border-color:#aa8948}
    .st-key-aeg_toolbar{padding:.14rem 0 .4rem;border-bottom:1px solid rgba(118,141,151,.36)}
    .st-key-aeg_toolbar button p,.st-key-aeg_network button p{font-size:.86rem;line-height:1.1}
    .st-key-aeg_toolbar button{min-height:2.32rem}
    .st-key-aeg_toolbar button[kind=primary]{background:#177568;color:white;border-color:#177568}
    .st-key-aeg_toolbar button[kind=primary]:hover{background:#125f56;border-color:#125f56;color:white}
    .st-key-aeg_nav [role=radiogroup]{gap:.15rem;flex-wrap:wrap}
    .st-key-aeg_nav [role=radiogroup] label{padding:.28rem .60rem .36rem;margin:0;
      border-bottom:2px solid transparent}
    .st-key-aeg_nav [role=radiogroup] label:has(input:checked){border-bottom-color:#239887;background:rgba(35,152,135,.11);font-weight:650}
    .st-key-aeg_nav [role=radiogroup] label:focus-within{outline:2px solid #3b9cb5}
    .st-key-aeg_nav [role=radiogroup] label>div:first-child:has(input){position:absolute;opacity:0;width:1px;height:1px}
    .aeg-readouts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.48rem;margin:.05rem 0 .25rem}
    .aeg-readout{min-width:0;border:1px solid rgba(116,141,153,.30);border-top:2px solid #639b9a;padding:.4rem .75rem;border-radius:.32rem}
    .aeg-readout.alert{border-top-color:#dd8b3b}.aeg-readout span,.aeg-readout small{display:block;font-size:.73rem}
    .aeg-readout strong{display:block;font:620 1.23rem/1.28 'Inter',system-ui,sans-serif;font-variant-numeric:tabular-nums}
    .aeg-readout small{opacity:.77;text-overflow:ellipsis;overflow:hidden;white-space:nowrap}
    .st-key-aeg_network{border:1px solid rgba(118,141,151,.40);border-radius:.5rem;overflow:hidden}
    .st-key-aeg_network>div{padding:.35rem .55rem}
    .st-key-aeg_network hr{margin:.3rem 0}
    .st-key-aeg_network [data-testid=stCaptionContainer] p{font-size:.75rem;letter-spacing:.025em}
    .st-key-aeg_output{padding:.52rem .85rem;border-left:3px solid #239588;background:rgba(106,144,158,.09)}
    @media(min-width:741px){.stMainBlockContainer{padding-left:1.8rem;padding-right:1.8rem}}
    @media(max-width:740px){.stMainBlockContainer{padding-left:.75rem;padding-right:.75rem}
      .aeg-heading{gap:.4rem .65rem;padding:.6rem .7rem}.aeg-doc{padding-left:.65rem}.aeg-state{margin-left:0}
      .aeg-readouts{grid-template-columns:repeat(2,minmax(0,1fr));gap:.25rem}.aeg-readout{padding:.28rem .45rem}
      .st-key-aeg_toolbar [data-testid=stHorizontalBlock]{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.2rem}
      .st-key-aeg_toolbar [data-testid=stColumn]{width:100%;min-width:0}.st-key-aeg_toolbar button{padding:.22rem}
      .st-key-aeg_nav [role=radiogroup] label{padding:.15rem .32rem}
      .st-key-aeg_network > div > [data-testid=stHorizontalBlock] > [data-testid=stColumn]:nth-child(2){order:-1}}
    </style>""")


def document_title(name: str, inventory: str, changes: int, *, status: str = "", scenario: str = "") -> None:
    """Identify the selected source, study state and outstanding changes."""
    text = f" · {changes} working change{'s' if changes != 1 else ''}" if changes else ""
    kind = "ok" if status == "converged" else "warn" if status in {"partial supply", "failed"} else ""
    chip = f'<span class="aeg-status {kind}">{escape(status.capitalize())}</span>' if status else ""
    st.html('<div class="aeg-heading"><h1>AEG<span>Lab</span></h1>'
            f'<div class="aeg-doc"><strong>{escape(name)}</strong><small>{escape(inventory + text)}</small></div>'
            f'<div class="aeg-state">{escape(scenario)}{chip}</div></div>')


def study_readouts(ws: Workspace) -> None:
    """Show extrema, rating coverage and violations from the exact active report."""
    if ws.report is None:
        return
    from .aeg_sweep import study_overview
    summary = study_overview(ws.report)
    cards = []
    for field, value, where in (("Minimum voltage", "min_vm_pu", "min_bus_id"), ("Maximum voltage", "max_vm_pu", "max_bus_id")):
        measured = summary[value]
        cards.append((field, f"{100*measured:.2f}%" if measured is not None else "—",
                      f"Nominal · bus {summary[where]}" if measured is not None else "No assessed bus",
                      summary["low_buses" if value == "min_vm_pu" else "high_buses"]))
    peak = summary["max_loading_percent"]
    count = summary["monitored_branches"]
    cards.append(("Peak thermal loading", f"{peak:.1f}%" if peak is not None else "—",
                  str(summary["max_loading_circuit"]) if count else "No assessed circuit rating", summary["overloaded_branches"]))
    cards.append(("Thermal overloads", str(summary["overloaded_branches"]) if count else "—",
                  f"{count:,} rated circuits assessed", summary["overloaded_branches"]))
    content = "".join(f'<div class="aeg-readout {"alert" if flag else ""}"><span>{escape(label)}</span>'
                      f'<strong>{escape(value)}</strong><small>{escape(detail)}</small></div>' for label,value,detail,flag in cards)
    st.html('<div class="aeg-readouts">' + content + '</div>')
