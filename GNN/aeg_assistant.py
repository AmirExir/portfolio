"""Local natural-language commands for the same actions as the AEGLab GUI."""
from __future__ import annotations

from collections.abc import Callable
import re
from typing import Any

import pandas as pd

HELP = ("Try “list branches”, “show bus 5”, “grow”, “show entire network”, “open <equipment ID>”, "
        "“undo edit”, “run power flow”, “run contingency on <equipment ID>”, or “which buses have low voltage?”. "
        "Use “open bus view 5” to navigate and “take bus 5 out of service” to change its state.")
KINDS = {"branches": "branch", "lines": "line", "buses": "bus", "transformers": "trafo",
         "generators": "generation", "loads": "load", "shunts": "shunt", "switches": "switch",
         "equipment": "all", "all": "all"}
ALIASES = {"circuit": "branch", "transformer": "trafo", "generator": "gen"}


def resolve_equipment(case: Any, query: str) -> str:
    """Match exact equipment keys, source bus numbers or an unambiguous inventory name."""
    query = query.strip().strip('`"')
    items = case.equipment
    keys = items.equipment_id.astype(str)
    match = keys.str.casefold().eq(query.casefold())
    if match.any():
        return str(keys[match].item())
    bus = re.fullmatch(r"bus\s+(\d+)", query, re.I)
    if bus:
        selected = case.buses[case.buses.bus_id.eq(int(bus[1]))]
        if len(selected) == 1:
            return str(selected.equipment_id.item())
    terminals = re.fullmatch(r"(?:branch|circuit|line|transformer) (?:from )?(?:bus )?(\d+) (?:to|and|-) (?:bus )?(\d+)", query, re.I)
    if terminals:
        a, b = map(int, terminals.groups())
        links = case.branches
        subset = links[((links.from_bus == a) & (links.to_bus == b)) | ((links.from_bus == b) & (links.to_bus == a))]
        if query.lower().startswith(("line ", "transformer ")):
            subset = subset[subset.kind.str.casefold().eq(query.split()[0].lower())]
        if len(subset) == 1:
            return str(subset.branch_id.item())
        if len(subset) > 1:
            raise ValueError("Parallel circuits share these buses. Choose a source ID: " + ", ".join(subset.branch_id.head(8)))
        raise ValueError(f"No matching circuit connects buses {a} and {b}.")
    # Accept a type followed by the full key. Never infer equipment by a display row number.
    typed = re.fullmatch(r"(branch|circuit|line|transformer|bus|load|generator|gen|shunt|switch)\s+(.+)", query, re.I)
    if typed:
        kind = ALIASES.get(typed[1].lower(), typed[1].lower())
        if kind == "branch":
            subset = items[items.equipment_id.isin(case.branches.branch_id)]
        else:
            subset = items[items.pp_table.str.casefold().eq(kind) | items.kind.str.casefold().eq(kind)]
        possible = {typed[2].casefold(), f"{kind}:{typed[2].casefold()}"}
        candidates = subset[subset.equipment_id.str.casefold().isin(possible)]
        search, items = typed[2], subset
    else:
        candidates, search = items.iloc[:0], query
    if candidates.empty:
        names = items.get("name", pd.Series("", index=items.index)).fillna("").astype(str)
        candidates = items[names.str.casefold().eq(search.casefold())]
    if len(candidates) == 1:
        return str(candidates.equipment_id.item())
    if len(candidates) > 1:
        raise ValueError("Multiple matches. Use the inventory ID: " + ", ".join(candidates.equipment_id.head(8)))
    raise ValueError(f"No exact match for {query!r}. Copy an equipment ID from the inventory.")


def run_command(case: Any, prompt: str, execute: Callable[..., str],
                specialist: Callable[[str], str] | None = None) -> str:
    """Parse one instruction and dispatch only exact, enumerated study actions."""
    sentence = re.sub(r"\s+", " ", prompt.strip()).rstrip("?.!").strip()
    if not 0 < len(sentence) <= 300:
        raise ValueError("Enter one command of up to 300 characters.")
    sentence = re.sub(r"^(?:(?:please|can you|could you)\s+)+", "", sentence, flags=re.I)
    words = sentence.casefold()
    if words in ("help", "commands", "what can you do"):
        return HELP
    actions = {"grow": "grow", "grow one hop": "grow", "grow the one-line": "grow", "expand": "grow",
               "shrink": "shrink", "previous view": "shrink", "show entire network": "all",
               "show all buses on the map": "all", "show full network": "all", "undo edit": "undo_edit",
               "undo switching": "undo_edit", "run power flow": "run_ac", "run the power flow": "run_ac",
               "solve": "run_ac", "run ac": "run_ac", "run steady state": "run_ac", "run steady-state": "run_ac",
               "run all circuit outages": "run_sweep", "run all contingencies": "run_sweep",
               "results": "results", "show results": "results", "status": "state", "what case is loaded": "state"}
    if words in actions:
        return execute(actions[words])
    if words in ("run kundur stability", "run pscad", "run stability", "run emt") or words.startswith("run pscad project "):
        return specialist(sentence) if specialist else "Open Stability & EMT to choose the dynamic case and event."
    listed = re.fullmatch(r"(?:list|show)(?: all)? (branches|lines|buses|transformers|generators|loads|shunts|switches|equipment|all)", words)
    if listed:
        return execute("list", kind=KINDS[listed[1]])
    if re.fullmatch(r"(?:show|list|which|where are)(?: (?:the|buses|lines|branches|are|have|with|had|got|at))* (low voltage|high voltage|overloads|overloaded|violations)(?: buses| lines| branches)?", words):
        kind = ("low" if "low voltage" in words else "high" if "high voltage" in words
                else "all" if "violations" in words else "thermal")
        return execute("violations", kind=kind)
    busview = re.fullmatch(r"(show bus|focus bus|open bus view|grow from bus)\s+(\d+)", words)
    if busview:
        result = execute("focus_bus", bus_id=int(busview[2]))
        return execute("grow") if busview[1].startswith("grow") else result
    change = re.fullmatch(r"(open|close|disconnect|reconnect) (.+)", sentence, re.I)
    put = re.fullmatch(r"(?:take|put|set) (.+?) (out of|in|into) service", sentence, re.I)
    if change or put:
        ref, state = ((change[2], change[1].lower() in ("close", "reconnect")) if change
                      else (put[1], put[2].lower() != "out of"))
        return execute("set_service", equipment_id=resolve_equipment(case, ref), in_service=state)
    outage = re.fullmatch(r"(?:run |study )?(?:n[-−]1|contingenc(?:y|ies))(?: analysis)?(?: on| for)? (.+)", sentence, re.I)
    if outage:
        refs = [resolve_equipment(case, part) for part in outage[1].split(",")]
        return execute("run_contingencies", outages=refs)
    focus = re.fullmatch(r"(show|focus|add) (.+)", sentence, re.I)
    if focus:
        return execute("append" if focus[1].lower() == "add" else "focus", equipment_id=resolve_equipment(case, focus[2]))
    return HELP


def show_study_assistant(case: Any, execute: Callable[..., str]) -> None:
    """Display a case-scoped, session-local chat transcript and the shared study dispatcher."""
    import streamlit as st
    from .aeg_specialist import specialist_command

    with st.expander("Study assistant", expanded=True):
        example = str(case.branches.branch_id.iloc[0]) if len(case.branches) else str(case.buses.equipment_id.iloc[0])
        st.caption(f'Use a source ID. Try “show bus {int(case.buses.bus_id.iloc[0])}”, “grow”, “open {example}”, '
                   '“run power flow”, or “help”. Commands run in this session.')
        key = f"aeg_chat_history_{case.source_sha256}"
        history = st.session_state.setdefault(key, [])
        for role, message in history:
            st.chat_message(role).text(message)
        prompt = st.chat_input("Ask AEGLab to inspect or run a study", max_chars=300, key="aeg_chat_prompt")
        if prompt:
            try:
                with st.spinner("Applying study command…"):
                    response = run_command(case, prompt, execute, specialist_command)
            except (ValueError, RuntimeError) as exc:
                response = str(exc)
            st.session_state[key] = (history + [("user", prompt), ("assistant", response)])[-30:]
            st.rerun()
