"""Document identity, study instruments and accessible workbench presentation for AEGLab."""
from html import escape
import streamlit as st
from .aeg_workspace import Workspace


def desk_style() -> None:
    """Lay out the document, command bar, navigation rail, readouts and network panes."""
    st.html("""<style>
    :root{--aeg-line:rgba(109,137,151,.34);--aeg-soft:rgba(132,158,168,.09);--aeg-accent:#22867e}
    .stMainBlockContainer{padding-top:1rem;padding-bottom:2.25rem;max-width:1850px}
    [data-testid=stHeader]{height:.65rem;background:transparent;pointer-events:none}
    [data-testid=stHeader] [data-testid=stToolbar]{display:none}
    .stMainBlockContainer [data-testid=stVerticalBlock]{gap:.52rem}
    .aeg-heading{display:flex;align-items:center;gap:1.55rem;min-height:66px;padding:.5rem 1.2rem;
      background:#122c3a;color:#f5fafb;border-radius:.48rem .48rem 0 0;box-shadow:inset 0 -3px #32998c}
    .aeg-brand{display:flex;align-items:center;gap:.68rem}
    .aeg-brand h1{font:720 1.49rem/1 'Inter',system-ui,sans-serif;letter-spacing:-.055em;color:inherit;padding:0!important;margin:0!important}
    .aeg-brand h1 span{color:#80e4c6}.aeg-brand small{display:block;font-size:.68rem;color:#ccdddf;margin-top:.22rem}
    .aeg-doc{border-left:1px solid #486370;padding-left:1.45rem;min-width:0}
    .aeg-doc strong,.aeg-doc small{display:block}.aeg-doc strong{font:600 .98rem/1.2 'Inter',system-ui,sans-serif;overflow-wrap:anywhere}
    .aeg-doc small{color:#b7cbd2;margin-top:.18rem;font-size:.73rem;font-variant-numeric:tabular-nums}
    .aeg-state{margin-left:auto;display:flex;align-items:center;gap:.65rem;font-size:.78rem;color:#cad9df;text-align:right}
    .aeg-status{border:1px solid #68828e;border-radius:1rem;padding:.15rem .6rem;color:white}
    .aeg-status.ok{color:#b3eed8;border-color:#3e806c;background:#1a403e}
    .aeg-status.warn{color:#ffdfad;border-color:#ac8d53}
    .st-key-aeg_nav{background:var(--aeg-soft);border:1px solid var(--aeg-line);border-top:0}
    .st-key-aeg_nav [role=radiogroup],.st-key-aeg_views [role=radiogroup]{gap:.12rem;flex-wrap:wrap}
    .st-key-aeg_nav [role=radiogroup] label,.st-key-aeg_views [role=radiogroup] label{
      position:relative;margin:0;min-width:0;border-bottom:3px solid transparent;cursor:pointer}
    .st-key-aeg_nav [role=radiogroup] label{padding:.42rem .8rem .29rem}
    .st-key-aeg_nav label p,.st-key-aeg_views label p{font-size:.88rem;line-height:1.32}
    .st-key-aeg_nav [role=radiogroup] label:has(input:checked){background:rgba(35,152,135,.13);border-bottom-color:var(--aeg-accent);font-weight:650}
    .st-key-aeg_views [role=radiogroup] label{padding:.27rem .46rem;border:1px solid transparent;border-radius:.27rem}
    .st-key-aeg_views [role=radiogroup] label:has(input:checked){border-color:var(--aeg-line);background:rgba(89,136,147,.14)}
    .st-key-aeg_nav [role=radiogroup] label:focus-within,.st-key-aeg_views [role=radiogroup] label:focus-within{outline:2px solid #4499aa}
    .st-key-aeg_nav [role=radiogroup] label[data-baseweb=radio]>div:first-child,.st-key-aeg_views [role=radiogroup] label[data-baseweb=radio]>div:first-child{display:none}
    .st-key-aeg_toolbar{padding:.14rem 0 .46rem;border-bottom:1px solid var(--aeg-line)}
    .st-key-aeg_toolbar button p,.st-key-aeg_network button p{font-size:.84rem;line-height:1.18}
    .st-key-aeg_toolbar button{min-height:2.13rem}
    .st-key-aeg_toolbar button[kind=primary]{background:#146c64;color:white;border-color:#146c64}
    .st-key-aeg_toolbar button[kind=primary]:hover{background:#0e554e}
    .aeg-readouts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--aeg-line);
      border-radius:.35rem;margin:.05rem 0 .18rem;overflow:hidden}
    .aeg-readout{min-width:0;padding:.42rem .85rem;border-right:1px solid var(--aeg-line);border-left:2px solid transparent}
    .aeg-readout:last-child{border-right:0}.aeg-readout.alert{border-left-color:#d48837}
    .aeg-readout span,.aeg-readout small{display:block;font-size:.71rem}
    .aeg-readout strong{display:block;font:630 1.24rem/1.2 'Inter',system-ui,sans-serif;font-variant-numeric:tabular-nums}
    .aeg-readout small{opacity:.75;text-overflow:ellipsis;overflow:hidden;white-space:nowrap}
    .st-key-aeg_network{border:1px solid var(--aeg-line);border-radius:.42rem;overflow:hidden}
    .st-key-aeg_network>div{padding:.4rem .7rem}.st-key-aeg_network hr{margin:.3rem 0}
    .st-key-aeg_network [data-testid=stCaptionContainer] p{font-size:.76rem}
    .st-key-aeg_meter_controls{background:var(--aeg-soft);border:1px solid var(--aeg-line);
      border-radius:.35rem;padding:.35rem .6rem;gap:.35rem .85rem}
    .st-key-aeg_meter_controls label[data-baseweb=checkbox]>div:has(+ input:checked:enabled){
      background-color:var(--aeg-accent)}
    .aeg-sheet-title{display:flex;align-items:baseline;justify-content:space-between;gap:.5rem;margin:.1rem 0 .25rem}
    .aeg-sheet-title strong{font-size:1rem}.aeg-sheet-title small{opacity:.72;font-size:.74rem;font-variant-numeric:tabular-nums}
    @media(min-width:900px){.st-key-aeg_nav [role=radiogroup]{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:0}.st-key-aeg_nav [role=radiogroup] label{justify-content:center;padding:.55rem .25rem .42rem}}
    @media(min-width:741px){.stMainBlockContainer{padding-left:1.65rem;padding-right:1.65rem}}
    @media(max-width:740px){
      .stMainBlockContainer{padding-left:.65rem;padding-right:.65rem}
      .aeg-heading{flex-wrap:wrap;gap:.4rem .8rem;padding:.55rem .74rem}.aeg-doc{border:0;padding:0;flex:1 1 46%}
      .aeg-state{margin-left:0}.aeg-brand small{font-size:.62rem}
      .aeg-readouts{grid-template-columns:repeat(2,minmax(0,1fr))}.aeg-readout{padding:.28rem .45rem}
      .st-key-aeg_nav [role=radiogroup] label,.st-key-aeg_views [role=radiogroup] label{padding:.22rem .38rem}
      .st-key-aeg_toolbar [data-testid=stHorizontalBlock]{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.23rem}
      .st-key-aeg_toolbar [data-testid=stColumn]{width:100%;min-width:0}
      .st-key-aeg_toolbar [data-testid=stColumn]:nth-child(n+3){grid-column:1/-1}
    }
    </style>""")


def document_title(name: str, inventory: str, changes: int, *, status: str = "", scenario: str = "") -> None:
    """Identify the selected source, study state and outstanding changes."""
    text = f" · {changes} working change{'s' if changes != 1 else ''}" if changes else ""
    kind = "ok" if status == "converged" else "warn" if status in {"partial supply", "failed"} else ""
    chip = f'<span class="aeg-status {kind}">{escape(status.capitalize())}</span>' if status else ""
    st.html('<div class="aeg-heading"><div class="aeg-brand"><div><h1>AEG<span>Lab</span></h1>'
            '<small>Advanced Engineering Graph Lab</small></div></div>'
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
