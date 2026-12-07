"""AC study measurements and source-identified engineering exports."""
import json
import pandas as pd
import streamlit as st

from .aeg_workspace import Workspace


def results_view(ws: Workspace) -> None:
    """Show study coverage, all device measurements and machine-readable outputs."""
    from GNN.aeg_sweep import show_sweep
    show_sweep(ws)
    report = ws.report
    if not report:
        st.info("Run AC power flow, select N−1 contingencies, or open a full outage result from the sweep.")
        return
    rows = []
    for key, r in ws.reports.items():
        s = r["summary"]
        rows.append({"Scenario": key, "Status": r["status"], "Buses assessed": s["monitored_buses"],
                     "Low": s["low_buses"] if s["monitored_buses"] else None,
                     "High": s["high_buses"] if s["monitored_buses"] else None,
                     "Circuits assessed": s["monitored_branches"],
                     "Overloads": s["overloaded_branches"] if s["monitored_branches"] else None,
                     "Unsupplied buses": s["unsupplied_buses"], "Unrated circuits": s["unrated_branches"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for message in report["diagnostics"]:
        st.warning(str(message))
    st.write(f"**{ws.selected_report}** · {report['status']}")
    solver = report["solver"]
    limits = report["limits"]
    base = report["outage"] is None
    low = limits["low_pu" if base else "post_low_pu"]
    high = limits["high_pu" if base else "post_high_pu"]
    st.caption(f"{solver['engine']} {solver['version']} · {solver['base_mva']:g} MVA system base · "
               f"{low:g}–{high:g} pu at buses above {limits['min_kv_exclusive']:g} kV · "
               f"{limits['thermal_percent']:g}% of the applied circuit rating.")
    st.write(ws.execute("results"))
    with st.expander("Solver assumptions and source-limit checks"):
        for statement in report["assumptions"]:
            st.write(statement)
        if report.get("source_limit_violations"):
            st.dataframe(pd.DataFrame(report["source_limit_violations"]), hide_index=True, use_container_width=True)
    only = st.checkbox("Show violations only", value=False,
                       help="Filter the visible tables to assessed low/high voltages or overloads. CSV downloads include every row.")
    for key, title, status, flag in [("buses", "Bus voltages", "voltage_status", ["Low", "High"]),
                                      ("branches", "Branch loadings", "thermal_status", ["Overloaded"])]:
        frame = pd.DataFrame(report[key])
        st.subheader(title, help=("Voltage magnitude and phase angle from the selected AC solution. "
                                  "The status uses this study's voltage bands." if key == "buses" else
                                  "Loading uses the applied circuit rating for the selected base or outage. Check rating basis and coverage."))
        filtered = frame[frame[status].isin(flag)] if only and status in frame else frame
        headings = {"bus_id": "Bus ID", "equipment_id": "Equipment ID", "nominal_kv": "Nominal kV",
                    "vm_pu": "Voltage (pu)", "angle_degree": "Angle (°)", "voltage_status": "Voltage status",
                    "loading_percent": "Loading (% applied rating)", "thermal_status": "Thermal status",
                    "rating_mva": "Applied rating (MVA)", "terminal_max_mva": "Max terminal MVA"}
        st.dataframe(filtered.rename(columns=headings), hide_index=True, use_container_width=True)
        exported = frame.assign(case_id=report["case_id"], source_sha256=report["source_sha256"],
                                created_utc=report["created_utc"], scenario=report["scenario"], outage=report["outage"],
                                solver_version=solver["version"], runner_sha256=solver["runner_sha256"],
                                working_edits=json.dumps(report["edits"]), working_setpoints=json.dumps(report["parameters"]), limits=json.dumps(limits))
        if definition := report.get("contingency_definition"):
            exported = exported.assign(contingency_name=definition["name"], contingency_file=definition["file"],
                                       contingency_file_sha256=definition["sha256"])
        for col in exported.select_dtypes(include=["object", "string"]):
            exported[col] = exported[col].map(lambda v: "'" + v if isinstance(v, str) and
                                              v.lstrip().startswith(("=", "+", "-", "@")) else v)
        st.download_button(f"Download {key} CSV", exported.to_csv(index=False).encode(), file_name=f"{ws.case.case_id}-{key}.csv",
                           mime="text/csv", key=f"aeg_csv_{key}")
    output = dict(case_id=ws.case.case_id, source_sha256=ws.case.source_sha256, selected=ws.selected_report,
                  studies=ws.reports)
    st.download_button("Download complete study JSON", json.dumps(output, allow_nan=False, indent=2).encode(),
                       file_name=f"{ws.case.case_id}-studies.json", mime="application/json")
