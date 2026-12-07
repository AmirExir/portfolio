"""Compact screening of every in-service circuit as an independent AC outage."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from .aeg_case import AegCase
from .aeg_studies import StudyLimits, solve_case

if TYPE_CHECKING:
    from .aeg_workspace import Workspace


MAX_SWEEP_CIRCUITS = 100


def _active_ids(case: AegCase, edits: Mapping[str, bool]) -> list[str]:
    if len(case.branches) > MAX_SWEEP_CIRCUITS:
        raise ValueError(f"The interactive all-circuit sweep supports cases with up to {MAX_SWEEP_CIRCUITS} circuits.")
    # Read device service flags from the equipment inventory. A branch's own service
    # flag and its terminal switches are distinct inputs. Keep that distinction in the report.
    flags = case.equipment.set_index("equipment_id").in_service
    return [uid for uid in case.branches.branch_id if edits.get(uid, flags.at[uid])]


def study_overview(report: dict) -> dict:
    """Summarize only assessed quantities for the selected AC case or outage."""
    buses = [r for r in report["buses"] if r["voltage_status"] in ("Low", "High", "In range")]
    branches = [r for r in report["branches"] if r["loading_percent"] is not None]
    low = min(buses, key=lambda b: b["vm_pu"], default={})
    high = max(buses, key=lambda b: b["vm_pu"], default={})
    peak = max(branches, key=lambda b: b["loading_percent"], default={})
    summary = report["summary"].copy()
    if not buses:
        summary.update(low_buses=None, high_buses=None)
    if not branches:
        summary.update(overloaded_branches=None)
    return dict(status=report["status"], **summary, min_vm_pu=low.get("vm_pu"), min_bus_id=low.get("bus_id"),
                max_vm_pu=high.get("vm_pu"), max_bus_id=high.get("bus_id"),
                max_loading_percent=peak.get("loading_percent"), max_loading_circuit=peak.get("branch_id"),
                diagnostics=report["diagnostics"])


def run_sweep(case: AegCase, edits: Mapping[str, bool] | None = None, *, limits: StudyLimits | None = None,
              parameters: Mapping[str, Mapping[str, float | None]] | None = None,
              progress: Callable[[int, int, str], None] | None = None) -> dict:
    """Solve the working base and independently trip each in-service two-terminal circuit once.

    Results are in source order. The counts and extrema describe each absolute state using
    its applicable criteria. A null violation count means the corresponding coverage was zero.
    """
    edits = dict(edits or {})
    limits = limits or StudyLimits()
    selected = _active_ids(case, edits)
    if not selected:
        raise ValueError("This working case has no in-service circuits to take out of service.")
    started = datetime.now(timezone.utc).isoformat()
    base = solve_case(case, edits, limits=limits, parameters=parameters)
    connections = {r["branch_id"]: r for r in base["branches"]}
    records = []
    for count, uid in enumerate(selected, start=1):
        post = solve_case(case, edits, limits=limits, outage=uid, parameters=parameters)
        branch = connections[uid]
        records.append(dict(outage=uid, kind=branch["kind"], from_bus=branch["from_bus"],
                            to_bus=branch["to_bus"], base_connection=branch["connection_status"], **study_overview(post)))
        if progress:
            progress(count, len(selected), uid)
    return dict(schema_version=1, case_id=case.case_id, source_sha256=case.source_sha256, case_name=case.name,
                edits=base["edits"], parameters=base["parameters"], limits=base["limits"],
                started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
                sweep_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), solver=base["solver"],
                assumptions=base["assumptions"], case_notes=base["case_notes"],
                selection="One independent outage per in-service circuit, in source order, including transformer branches. "
                          "Terminal switch positions and bus availability are retained from the working case.",
                total_circuits=len(case.branches), attempted=len(records),
                status_counts=dict(Counter(row["status"] for row in records)), base=study_overview(base), outages=records)


def sweep_csv(report: dict) -> bytes:
    """Export one row per outage with its case, study settings and execution provenance."""
    data = pd.DataFrame(report["outages"])
    data["diagnostics"] = data.diagnostics.map(json.dumps)
    data["case_id"] = report["case_id"]
    data["source_sha256"] = report["source_sha256"]
    data["completed_utc"] = report["completed_utc"]
    data["solver"] = report["solver"]["engine"]
    data["solver_version"] = report["solver"]["version"]
    data["runner_sha256"] = report["solver"]["runner_sha256"]
    data["sweep_sha256"] = report["sweep_sha256"]
    data["study_limits"] = json.dumps(report["limits"], sort_keys=True)
    data["working_edits"] = json.dumps(report["edits"], sort_keys=True)
    data["working_setpoints"] = json.dumps(report["parameters"], sort_keys=True)
    data["working_names"] = json.dumps(report.get("working_names", {}), sort_keys=True)
    return data.to_csv(index=False).encode()


def show_sweep(ws: Workspace, *, expanded: bool = False) -> None:
    """Run, inspect and export the active session's complete small-case circuit sweep."""
    import streamlit as st

    previous = ws.sweep_report
    with st.expander("All-circuit N−1 sweep", expanded=expanded):
        if len(ws.case.branches) > MAX_SWEEP_CIRCUITS:
            st.caption(f"This case has {len(ws.case.branches):,} circuits. The interactive sweep covers cases up to "
                       f"{MAX_SWEEP_CIRCUITS} circuits. Choose Selected equipment in Contingencies to study specific outages.")
            return
        ids = _active_ids(ws.case, ws.edits)
        st.caption(f"Solve the working base, then {len(ids)} independent line and transformer outages. "
                   "Each circuit’s service flag determines inclusion. The table includes its initial connection state.")
        if st.button("Run all circuit outages", disabled=not ids, key="aeg_run_circuit_sweep",
                     help="Run one independent AC power flow per eligible circuit outage and report convergence, supply and violations."):
            counter = st.progress(0.0, text="Solving the working base…")
            def update(done: int, total: int, uid: str) -> None:
                counter.progress(done / total, text=f"{done}/{total} outages completed · {uid}")
            try:
                ws.execute("run_sweep", progress=update)
                previous = ws.sweep_report
            except (ValueError, ArithmeticError, RuntimeError) as error:
                st.error(f"Sweep stopped before completion. {error}")
                return
            finally:
                counter.empty()
        if not previous:
            return
        outcomes = ", ".join(f"{n} {label}" for label, n in previous["status_counts"].items())
        st.write(f"Working base {previous['base']['status']} · {previous['attempted']} outages · {outcomes}.")
        st.caption("Voltage extrema cover assessed buses. Peak loading uses the applied rating. Empty results indicate "
                   "zero monitoring coverage or an unsuccessful solve.")
        table = pd.DataFrame(previous["outages"])
        shown = ["outage", "status", "base_connection", "monitored_buses", "low_buses", "high_buses",
                 "monitored_branches", "overloaded_branches", "unsupplied_buses", "unsupplied_scheduled_load_mw",
                 "min_vm_pu", "max_vm_pu", "max_loading_percent"]
        labels = {"outage": "Circuit outage", "status": "Solve status", "base_connection": "Base connection",
                  "monitored_buses": "Buses assessed", "low_buses": "Low V", "high_buses": "High V",
                  "monitored_branches": "Circuits assessed", "overloaded_branches": "Overloads",
                  "unsupplied_buses": "Unsupplied buses", "unsupplied_scheduled_load_mw": "Unsupplied load (MW)",
                  "min_vm_pu": "Minimum V (pu)", "max_vm_pu": "Maximum V (pu)", "max_loading_percent": "Peak loading (%)"}
        st.dataframe(table[shown].rename(columns=labels), hide_index=True, use_container_width=True)
        choice = st.selectbox("Sweep outage to inspect", table.outage.tolist(), key="aeg_sweep_drilldown")
        if st.button("Open full outage result", key="aeg_sweep_open"):
            ws.execute("run_contingencies", outages=[choice])
            st.rerun()
        cols = st.columns(2)
        cols[0].download_button("Download sweep CSV", sweep_csv(previous), "circuit_outages.csv", "text/csv",
                                key="aeg_sweep_csv")
        cols[1].download_button("Download sweep JSON", json.dumps(previous, allow_nan=False, indent=2),
                                "circuit_outages.json", "application/json", key="aeg_sweep_json")
