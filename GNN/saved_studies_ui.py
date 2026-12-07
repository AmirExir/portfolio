"""Browse saved AC transmission and public positive-sequence dynamic results."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GNN.study_results import chronological_table, intact_thermal_table, transmission_tables, voltage_trace
from GNN.study_charts import alarm_rates


def show_transmission(report: dict) -> None:
    """Render recorded solver outcomes and binary errors on the held-out groups."""
    accepted, attempted, reasons, metrics, missing = transmission_tables(report)
    st.header(f"Transmission study · {report['case']}")
    st.caption(f"Seed {report['seed']} · {report['executed_at']} · {report['inventory']['bus']} buses")
    for column, label, value in zip(st.columns(3), ["Accepted scenarios", "Attempted scenarios", "Rejected scenarios"],
                                    [accepted, attempted, attempted - accepted]):
        column.metric(label, f"{value:,}")
    if not reasons.empty:
        st.subheader("Rejected attempts")
        st.dataframe(reasons, hide_index=True, use_container_width=True)
    st.subheader("Held-out violation detection")
    st.caption("Counts refer to monitored entities in accepted test scenarios. Actual positives equal true positives plus false negatives.")
    if comparison := report.get("reference_voltage_comparison"):
        st.write(comparison["selection"])
        st.caption("Feature-model counts below use their respective validation-selected cutoff. "
                   "The unchanged base voltage supplies the deterministic comparator.")
    if not metrics.empty:
        chart_rows = metrics.assign(Series=metrics["Output"] + " · " + metrics["Model"])
        st.plotly_chart(alarm_rates(chart_rows, "Series"), use_container_width=True)
        st.dataframe(metrics, hide_index=True, use_container_width=True)
    for message in missing:
        st.info(message)
    with st.expander("Study scope and criteria"):
        st.write(report["sampling"])
        st.write(report["topology"])
        st.write(report["study_limits"])
        st.json(report["scope"])
        st.json(report["inventory"])


def show_dynamics(report: dict, path: Path) -> None:
    """Render sampled post-clear recovery and intact-equilibrium modal measurements."""
    st.header(f"Dynamic study · {report['case']}")
    sim, event = report["simulation"], report["event"]
    if sim["converged"] is not True:
        raise ValueError("The saved report does not identify a converged time-domain study.")
    st.caption(f"{event['type']} · {report['executed_at_utc']} · {sim['run_horizon_s']:g} s horizon")
    st.write(f"Fault applied at {event['applied_s']:g} s and cleared at {event['cleared_s']:g} s. "
             f"The integration step requested was {1000 * sim['requested_step_s']:.3f} ms. "
             f"{report['eligible_buses']} of {report['all_buses']} buses fall in the voltage scope.")
    st.subheader("Voltage recovery")
    st.caption(f"Times start at clearing. The first return uses the first stored post-clearing sample at or above "
               f"{report['threshold_pu']:.2f} pu. The sustained return extends to the final recorded sample.")
    recovery = pd.DataFrame(report["recovery"]).rename(columns={
        "bus": "Bus", "nominal_kv": "Nominal voltage (kV)", "min_post_clear_pu": "Minimum after clearing (pu)",
        "first_return_after_clear_s": "First return (s)", "stays_above_through_trace_after_clear_s": "Sustained return (s)"})
    st.dataframe(recovery[["Bus", "Nominal voltage (kV)", "Minimum after clearing (pu)", "First return (s)",
                           "Sustained return (s)"]], hide_index=True, use_container_width=True)
    trace_file = path.with_suffix(".csv")
    if report.get("trace_csv_sha256") and trace_file.is_file():
        try:
            trace = voltage_trace(trace_file, report)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            st.error(f"Cannot verify the voltage trace. {exc}")
        else:
            fig = go.Figure()
            for col in trace:
                fig.add_scatter(x=trace.index, y=trace[col], mode="lines", name=col)
            fig.add_hline(y=report["threshold_pu"], line_dash="dash", annotation_text="Recovery threshold")
            fig.add_vline(x=event["cleared_s"], line_dash="dot", annotation_text="Clearing")
            fig.update_layout(xaxis_title="Simulation time (s)", yaxis_title="Bus voltage (pu)", height=390)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("A matching local trace CSV and its recorded checksum are needed to display waveforms.")
    st.subheader("Intact-equilibrium oscillatory modes")
    st.caption(report["modal_scope"])
    modes = pd.DataFrame([{"Damped frequency (Hz)": row["damped_hz"], "Damping (%)": row["damping_percent"]}
                          for row in report["modes"]])
    st.dataframe(modes, hide_index=True, use_container_width=True)
    with st.expander("Event and criteria source"):
        st.json(event)
        st.json(report["criteria_reference"])


def show_phase(report: dict) -> None:
    """Render held-out bus-phase voltage error and confusion counts on the IEEE-13 case."""
    study = report["study"]
    inventory = study["inventory"]
    st.header("Unbalanced voltage · IEEE 13-node feeder")
    st.caption(f"{inventory['compiled_bus_names']} named buses · {inventory['phase_nodes']} bus-phase nodes "
               f"· {study['converged_scenarios']} converged scenarios · {report['executed_at']}")
    st.write(f"Target: {study['voltage_units']}. Screening criterion: {study['criteria']}.")
    st.write(f"Held-out operating scenarios: {len(report['training']['splits']['test'])}.")
    rows = []
    for key, name in (("phase_gnn", "Phase GNN"), ("ridge", "Ridge regression"), ("nominal_snapshot", "Nominal snapshot")):
        result = report["test"][key]["all"]
        rows.append({"Model": name, "Voltage MAE (pu)": result["mae_pu"], "True positives": result["true_positives"],
                     "False positives": result["false_positives"], "False negatives": result["false_negatives"],
                     "Low voltages": result["low"], "High voltages": result["high"], "Test entities": result["observations"]})
    phase_scores = pd.DataFrame(rows)
    st.plotly_chart(alarm_rates(phase_scores, "Model"), use_container_width=True)
    st.dataframe(phase_scores, hide_index=True, use_container_width=True)
    st.caption("One fixed distribution topology was evaluated. Thermal ampacities and line-current prediction are outside this voltage study.")
    with st.expander("Source and operating assumptions"):
        st.write(study["solver_mode"])
        st.write(study["sampling"])
        st.json(inventory)
        st.text(f"Source revision: {study['source_revision']}")


def show_intact_thermal(report: dict) -> None:
    """Compare fixed operating decisions on valid 2,000-bus AC thermal cases."""
    st.header("Intact thermal study · ACTIVSg2000")
    scope, evaluation = report["group_generator_summary"], report["evaluation"]
    accepted = scope["accepted"]
    test = evaluation["split_support"]["test"]
    st.write(f"{accepted['scenarios']} of {sum(scope['status_counts'].values())} AC cases met the convergence, "
             f"generator capability and balance checks. {scope['also_in_voltage_band']['scenarios']} also had all "
             "monitored voltages inside the intact band.")
    st.write(f"{test['positives']} branch overloads occurred in {test['positive_groups']} of {test['groups']} "
             f"held-out operating groups. The target is maximum terminal MVA above the source continuous rating.")
    comparison = intact_thermal_table(evaluation)
    st.plotly_chart(alarm_rates(comparison, "Method"), use_container_width=True)
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    with st.expander("Sampling and model selection"):
        st.json(scope["status_counts"])
        st.json(evaluation["split_support"])
        st.json(evaluation["validation_cutoffs"])


def show_chronological(report: dict) -> None:
    """Show an independently sourced hourly profile applied to the fixed balanced feeder."""
    st.header(f"Hourly Oberrhein feeder study · {report['year_utc']}")
    st.caption(report["release"])
    st.write(f"{report['accepted_ac_hours']:,} of {report['calendar_hours']:,} UTC hours have an accepted "
             f"AC reference. {len(report['missing_inputs']):,} hours have missing inputs and "
             f"{len(report['rejected_ac_hours']):,} AC attempts were rejected.")
    st.write(report["mapping"])
    target = st.selectbox("Target", ["voltage", "thermal"], format_func=str.title)
    blocks = report["results"][target]
    period = st.selectbox("UTC period or training-factor range", ["all", *sorted(k for k in blocks if k != "all")])
    block = blocks[period]
    st.caption(f"{block['hours']:,} accepted hours · {block['entities']:,} equipment observations · "
               f"{block['positive_entities']:,} AC violations")
    st.dataframe(chronological_table(report, target, period), hide_index=True, use_container_width=True)
    st.caption(report["limitations"])


def show_saved_studies() -> None:
    """Display the selected source and its corresponding study outputs."""
    st.subheader("Saved study reports")
    folders = {"Transmission": ("ieee", "*.json"), "Large-grid thermal": ("ieee/thermal", "*-thermal-evaluation.json"),
               "Hourly feeder": ("feeder", "chronological-*.json"), "Unbalanced feeder": ("phase", "*.json"),
               "Dynamic stability": ("dynamics", "*.json")}
    family = st.radio("Study type", list(folders), horizontal=True)
    base = Path(os.environ.get("GNN_STUDY_DIR") or ROOT / "GNN" / "runs" / "reference")
    folder, pattern = folders[family]
    directory = base / folder
    try:
        files = sorted(path.name for path in directory.glob(pattern) if path.is_file())
        if not files:
            st.info(f"No saved {family.lower()} report in {directory}. Set GNN_STUDY_DIR to the reference study "
                    "directory or generate a report with the corresponding benchmark command.")
            st.caption("Open Graph learning → Benchmarks for the bundled evaluation results.")
            return
        selected = st.selectbox("Saved report", files)
        path = directory / selected
        raw = path.read_bytes()
        report = json.loads(raw)
        if not isinstance(report, dict):
            raise ValueError("Expected a JSON study report.")
        if family == "Transmission":
            show_transmission(report)
        elif family == "Large-grid thermal":
            show_intact_thermal(report)
        elif family == "Hourly feeder":
            show_chronological(report)
        elif family == "Dynamic stability":
            show_dynamics(report, path)
        else:
            show_phase(report)
        with st.expander("Saved evidence"):
            if family == "Unbalanced feeder":
                st.write("Source file SHA-256")
                st.json(report["study"]["source_sha256"])
            elif family == "Hourly feeder":
                st.text(f"Profile SHA-256: {report['source_sha256']}\nSource case SHA-256: {report['source_case_sha256']}")
                st.json(report["model_sha256"])
            else:
                st.text(f"Source case SHA-256: {report['case_sha256']}")
            st.text(f"Report SHA-256: {hashlib.sha256(raw).hexdigest()}")
            st.download_button("Download study report", raw, file_name=selected, mime="application/json")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        st.error(f"Cannot display the selected {family.lower()} evidence. {exc}")
