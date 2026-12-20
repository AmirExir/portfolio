"""Document identity, study instruments and accessible workbench presentation for AEGLab."""
from html import escape
import streamlit as st
from .aeg_workspace import Workspace


def desk_style() -> None:
    """Lay out the document, command bar, navigation rail, readouts and network panes."""
    st.html("""<style>
    :root{--aeg-line:rgba(109,137,151,.34);--aeg-soft:rgba(132,158,168,.09);--aeg-accent:#22867e}
    .stMainBlockContainer{padding-top:.75rem;padding-bottom:2.25rem;max-width:1850px}
    [data-testid=stDecoration]{display:none}
    [data-testid=stHeader]{height:.65rem;background:transparent;pointer-events:none}
    [data-testid=stHeader] [data-testid=stToolbar]{display:none}
    .stMainBlockContainer [data-testid=stVerticalBlock]{gap:.52rem}
    .aeg-heading{display:flex;align-items:center;gap:1.55rem;min-height:62px;padding:.5rem 1.2rem;
      background:#122c3a;color:#f5fafb;border-radius:.48rem .48rem 0 0;box-shadow:inset 0 -3px #32998c}
    .aeg-brand{display:flex;align-items:center;gap:.68rem}
    .aeg-brand h1{font:720 1.49rem/1 'Inter',system-ui,sans-serif;letter-spacing:-.055em;color:inherit;padding:0!important;margin:0!important}
    .aeg-brand h1 span{color:#80e4c6}.aeg-brand small{display:block;font-size:.68rem;color:#ccdddf;margin-top:.22rem}
    .aeg-doc{border-left:1px solid #486370;padding-left:1.45rem;min-width:0}
    .aeg-doc strong,.aeg-doc small{display:block}.aeg-doc strong{font:600 .98rem/1.2 'Inter',system-ui,sans-serif;overflow-wrap:anywhere}
    .aeg-doc small{color:#ccdee5;margin-top:.18rem;font-size:.8rem;font-variant-numeric:tabular-nums}
    .aeg-state{margin-left:auto;display:flex;align-items:center;gap:.65rem;font-size:.78rem;color:#cad9df;text-align:right}
    .aeg-status{border:1px solid #68828e;border-radius:1rem;padding:.15rem .6rem;color:white}
    .aeg-status.ok{color:#b3eed8;border-color:#3e806c;background:#1a403e}
    .aeg-status.warn{color:#ffdfad;border-color:#ac8d53}
    .st-key-aeg_nav{background:var(--aeg-soft);border:1px solid var(--aeg-line);border-top:0}
    :is(.st-key-aeg_nav,.st-key-aeg_views,.st-key-aeg_extent,.st-key-aeg_explorer_scope) [role=radiogroup]{
      gap:.12rem;flex-wrap:wrap}
    :is(.st-key-aeg_nav,.st-key-aeg_views,.st-key-aeg_extent,.st-key-aeg_explorer_scope) [role=radiogroup] label{
      position:relative;margin:0;min-width:0;white-space:nowrap;cursor:pointer;border-bottom:3px solid transparent}
    .st-key-aeg_nav [role=radiogroup] label{padding:.42rem .8rem .29rem}
    .st-key-aeg_nav label p,.st-key-aeg_views label p,.st-key-aeg_network label p{font-size:.9rem;line-height:1.4}
    .st-key-aeg_nav [role=radiogroup] label:has(input:checked){background:rgba(35,152,135,.13);border-bottom-color:var(--aeg-accent);font-weight:650}
    :is(.st-key-aeg_views,.st-key-aeg_extent,.st-key-aeg_explorer_scope) [role=radiogroup] label{
      padding:.34rem .5rem;border:1px solid transparent;border-radius:.3rem}
    :is(.st-key-aeg_views,.st-key-aeg_extent,.st-key-aeg_explorer_scope) [role=radiogroup] label:has(input:checked){
      border-color:rgba(35,137,125,.5);background:rgba(35,152,135,.12);font-weight:600}
    :is(.st-key-aeg_nav,.st-key-aeg_views,.st-key-aeg_extent,.st-key-aeg_explorer_scope) [role=radiogroup] label:hover{
      background:rgba(35,152,135,.16)}
    :is(.st-key-aeg_nav,.st-key-aeg_views,.st-key-aeg_extent,.st-key-aeg_explorer_scope) [role=radiogroup] label:has(:focus-visible){
      outline:2px solid #4499aa;outline-offset:-2px}
    :is(.st-key-aeg_nav,.st-key-aeg_views,.st-key-aeg_extent,.st-key-aeg_explorer_scope) label[data-baseweb=radio]>div:first-child{
      display:none}
    .st-key-aeg_toolbar,.st-key-aeg_commands{padding:.1rem 0 .5rem;border-bottom:1px solid var(--aeg-line)}
    :is(.st-key-aeg_toolbar,.st-key-aeg_commands,.st-key-aeg_network) button p{font-size:.88rem;line-height:1.28}
    :is(.st-key-aeg_toolbar,.st-key-aeg_commands,.st-key-aeg_network) button{min-height:2.2rem;border-radius:.32rem}
    .st-key-aeg_commands button[kind=primary]{background:#146c64;color:white;border-color:#146c64}
    .st-key-aeg_commands button[kind=primary]:hover{background:#0e554e}
    /* Only the case command row. Native documents and the Save As popover have their own layouts. */
    .st-key-aeg_commands>div>.stHorizontalBlock{display:grid;align-items:center;gap:.5rem;
      grid-template-columns:10.5rem 8rem minmax(0,1fr) 6rem}
    .st-key-aeg_commands>div>.stHorizontalBlock:has(> :nth-child(5)){
      grid-template-columns:10.5rem 8rem minmax(0,1fr) 12.5rem 6rem}
    .st-key-aeg_commands>div>.stHorizontalBlock>.stColumn{width:100%;min-width:0}
    .st-key-aeg_views [role=radiogroup]{justify-content:center}
    .aeg-readouts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--aeg-line);
      border-radius:.35rem;margin:.05rem 0 .18rem;overflow:hidden}
    .aeg-readout{min-width:0;padding:.42rem .85rem;border-right:1px solid var(--aeg-line);border-left:2px solid transparent}
    .aeg-readout:last-child{border-right:0}.aeg-readout.alert{border-left-color:#d48837}
    .aeg-readout span,.aeg-readout small{display:block;font-size:.8rem}
    .aeg-readout strong{display:block;font:630 1.24rem/1.2 'Inter',system-ui,sans-serif;font-variant-numeric:tabular-nums}
    .aeg-readout small{opacity:.84;overflow-wrap:anywhere}
    .st-key-aeg_network{border:1px solid var(--aeg-line);border-radius:.42rem;overflow:hidden}
    .st-key-aeg_network>div>.stHorizontalBlock{display:grid;grid-template-columns:clamp(20rem,28vw,26rem) minmax(0,1fr);gap:0}
    .st-key-aeg_network>div>.stHorizontalBlock>.stColumn{width:100%;min-width:0;padding:.7rem .85rem;container-type:inline-size}
    .st-key-aeg_network>div>.stHorizontalBlock>.stColumn:first-child{
      background:var(--aeg-soft);border-right:1px solid var(--aeg-line)}
    .st-key-aeg_network [data-testid=stCaptionContainer] p{font-size:.82rem;line-height:1.45}
    .st-key-aeg_explorer_scope,.st-key-aeg_extent{gap:.36rem;align-items:center}
    .st-key-aeg_explorer_scope{justify-content:space-between}
    .st-key-aeg_explorer_actions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.4rem}
    .st-key-aeg_explorer_actions :is(.stElementContainer,.stButton,button){width:100%}
    .st-key-aeg_explorer_actions button,.st-key-aeg_extent button{padding:.32rem .55rem}
    .aeg-selected{border-left:3px solid var(--aeg-accent);padding:.16rem .55rem;font-size:.9rem;overflow-wrap:anywhere}
    .st-key-aeg_meter_controls{background:var(--aeg-soft);border:1px solid var(--aeg-line);
      border-radius:.35rem;padding:.45rem .65rem;gap:.5rem 1rem;align-items:center}
    .st-key-aeg_meter_controls>.stElementContainer{flex:none;white-space:nowrap}
    .st-key-aeg_meter_controls p{font-size:.9rem}
    .st-key-aeg_network label[data-baseweb=checkbox]>div:has(+ input:checked:enabled){
      background-color:var(--aeg-accent)}
    .aeg-sheet-title{display:flex;align-items:baseline;flex-wrap:wrap;gap:.1rem .75rem}
    .aeg-sheet-title strong{font-size:1.06rem}.aeg-sheet-title small{opacity:.84;font-size:.83rem;font-variant-numeric:tabular-nums}
    @container (max-width:54rem){
      .st-key-aeg_meter_controls{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));column-gap:.4rem}
      .st-key-aeg_meter_controls>.stElementContainer:first-child{grid-column:1/-1}
    }
    @container (max-width:31rem){
      .st-key-aeg_meter_controls{grid-template-columns:repeat(2,minmax(0,1fr))}
      .st-key-aeg_extent>.stElementContainer:has([role=radiogroup]){flex-basis:100%}
    }
    @container (max-width:20rem){
      .st-key-aeg_meter_controls{display:flex;flex-wrap:wrap}
    }
    @media(min-width:900px){
      .st-key-aeg_nav [role=radiogroup] label{justify-content:center;padding:.54rem 1rem .42rem}
    }
    @media(max-width:1280px){
      .st-key-aeg_commands>div>.stHorizontalBlock>.stColumn:nth-child(3){grid-column:1/-1;grid-row:2}
      .st-key-aeg_commands>div>.stHorizontalBlock>.stColumn:last-child{grid-column:-2}
      .st-key-aeg_commands>div>.stHorizontalBlock>.stColumn:nth-child(4):not(:last-child){grid-column:4}
      .st-key-aeg_views [role=radiogroup]{justify-content:flex-start}
    }
    @media(max-width:860px){
      .st-key-aeg_network>div>.stHorizontalBlock{grid-template-columns:minmax(0,1fr)}
      .st-key-aeg_network>div>.stHorizontalBlock>.stColumn:first-child{
        grid-row:2;border-right:0;border-top:1px solid var(--aeg-line)}
    }
    @media(min-width:741px){.stMainBlockContainer{padding-left:1.25rem;padding-right:1.25rem}}
    @media(max-width:740px){
      .stMainBlockContainer{padding-left:.65rem;padding-right:.65rem}
      .aeg-heading{flex-wrap:wrap;gap:.4rem .8rem;padding:.55rem .74rem}.aeg-doc{border:0;padding:0;flex:1 1 46%}
      .aeg-state{margin-left:0}.aeg-brand small{font-size:.62rem}
      .aeg-readouts{grid-template-columns:repeat(2,minmax(0,1fr))}.aeg-readout{padding:.28rem .45rem}
      .aeg-readout:nth-child(n+3){border-top:1px solid var(--aeg-line)}
      .st-key-aeg_nav [role=radiogroup] label,.st-key-aeg_views [role=radiogroup] label{padding:.22rem .38rem}
      .st-key-aeg_commands>div>.stHorizontalBlock,.st-key-aeg_commands>div>.stHorizontalBlock:has(> :nth-child(5)){
        grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:.36rem}
      .st-key-aeg_commands>div>.stHorizontalBlock>.stColumn:nth-child(3){grid-row:auto;order:1}
      .st-key-aeg_commands>div>.stHorizontalBlock>.stColumn:nth-child(4):not(:last-child){grid-column:1}
      .st-key-aeg_network>div>.stHorizontalBlock>.stColumn{padding:.55rem}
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
