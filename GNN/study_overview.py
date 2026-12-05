"""Landing view for published screening benchmarks and the interactive solver routes."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from study_charts import alarm_rates


PROJECT = Path(__file__).resolve().parent
SNAPSHOT = PROJECT.parent / "assets" / "data" / "gnn-study.json"


def _route(column, filename: str, label: str) -> None:
    """Link through Streamlit's page object so hosted and local base paths both work."""
    column.page_link(st.Page(PROJECT / "pages" / filename), label=label)


def _show_study() -> None:
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    if snapshot["schema_version"] != 1 or not snapshot["studies"]:
        raise ValueError("Unsupported or empty benchmark summary.")
    studies = {s["id"]: s for s in snapshot["studies"]}
    choices = list(studies)
    study_id = st.selectbox("Benchmark", choices, format_func=lambda k: studies[k]["title"],
                            index=choices.index("tx_thermal") if "tx_thermal" in choices else 0)
    item = studies[study_id]
    st.subheader(item["case"])
    st.write(item["scope"])
    st.caption(f"Reference engine · {item['solver']}")
    if item["rows"]:
        targets = list(dict.fromkeys(row["target"] for row in item["rows"]))
        target = st.radio("Prediction target", targets, horizontal=True) if len(targets) > 1 else targets[0]
        entries = [row for row in item["rows"] if row["target"] == target]
        table = pd.DataFrame(entries).rename(columns={"method": "Method", "tp": "True positives",
                                                     "fn": "False negatives", "fp": "False positives"})
        support = table.iloc[0]
        columns = st.columns(3)
        coverage_label = "Evaluated hours" if study_id == "annual_feeder" else "Held-out cases"
        columns[0].metric(coverage_label, f"{item['coverage']['test_cases']:,}")
        columns[1].metric("Equipment observations", f"{int(support['observations']):,}")
        columns[2].metric("AC violations" if study_id != "phase_voltage" else "Phase voltage excursions",
                          f"{int(support['actual']):,}")
        st.plotly_chart(alarm_rates(table, "Method"), use_container_width=True)
        st.caption("Recall measures the share of actual violations detected. Precision measures the share "
                   "of issued alerts confirmed by the solver. An undefined rate has no bar.")
        st.dataframe(table[["Method", "True positives", "False positives", "False negatives"]],
                     hide_index=True, use_container_width=True)
        if "monthly" in item:
            from plotly import graph_objects as go
            months = sorted((r for r in item["monthly"] if r["target"] == target), key=lambda r: r["month"])
            fig = go.Figure()
            for key, name, color in (("recall", "Recall", "#287D82"), ("precision", "Precision", "#CA7536")):
                fig.add_scatter(x=[r["month"] for r in months], y=[r[key] for r in months], name=name,
                                mode="lines+markers", line_color=color,
                                customdata=[[r["hours"], r["fp"], r["fn"]] for r in months],
                                hovertemplate=("%{x} · %{y:.1%}<br>Accepted hours %{customdata[0]}"
                                              "<br>False alerts %{customdata[1]:,}<br>Missed %{customdata[2]:,}<extra>%{fullData.name}</extra>"))
            fig.update_layout(height=265, margin=dict(t=4, b=4, l=4, r=10), xaxis_title="Month (UTC)",
                              yaxis=dict(tickformat=".0%", title="Monthly GNN score"),
                              legend=dict(orientation="h", y=1.06))
            st.subheader("Point predictions over the year")
            st.plotly_chart(fig, use_container_width=True)
    else:
        results = item["measurements"]
        columns = st.columns(3)
        columns[0].metric("Monitored buses", results["monitored_buses"])
        columns[1].metric("Slowest voltage recovery", f"{results['slowest_recovery_s']:.3f} s")
        columns[2].metric("Minimum modal damping", f"{results['minimum_damping_percent']:.2f}%")
        st.caption(f"The least-damped intact mode oscillated at {results['mode_frequency_hz']:.3f} Hz.")
    with st.expander("Study criteria and evidence"):
        st.write(item["criteria"])
        st.json(item["coverage"])
        st.text(f"Recorded {item['executed_at']}\nSource report SHA-256 {item['report_sha256']}")
        st.json(item["source_hashes"])
        st.download_button("Download benchmark summary", json.dumps(item, indent=2), file_name=f"{study_id}.json",
                           mime="application/json")


def show_overview() -> None:
    """Show recorded evidence first and keep live screening and training directly accessible."""
    st.write("Compare grid-model predictions with independent power-system calculations on public test cases.")
    _route(st, "7_AEGLab.py", "Open AEGLab · explore equipment and run a study")
    try:
        _show_study()
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        st.error(f"Cannot display the benchmark summary. {exc}")

    st.subheader("Test an operating point")
    _route(st, "5_Network_explorer.py", "Explore the network model")
    _route(st, "6_Case_workbench.py", "Open the vendor case workbench")
    st.write("Choose a saved model, enter a seed and scenario index, select AC verification, then run the screen. "
             "Each screen uses its own dispatch profile. The live screens require the case and checkpoint files.")
    cols = st.columns(3)
    _route(cols[0], "1_Feeder_screen.py", "Feeder voltage or loading")
    _route(cols[1], "3_Transmission_screen.py", "Transmission voltage")
    _route(cols[2], "4_Transmission_thermal.py", "Transmission thermal")
    st.caption("To replay the intact thermal example, open Transmission thermal, keep seed 890123 and index 1, "
               "enable AC verification, then select Run thermal screen. Compare the alert counts with the "
               "3,206 verified branch loadings.")
    _route(st, "2_Study_results.py", "Browse full local study reports and waveforms")

    with st.expander("What solves each study?"):
        st.markdown(
            "**Balanced feeders and transmission.** pandapower runs Newton–Raphson AC power flow. "
            "For intact transmission thermal screening, a DC transfer approximation uses fixed base-case AC flows.\n\n"
            "**Unbalanced distribution.** DSS-Python uses the DSS-Extensions engine to solve the IEEE "
            "13-node feeder as a coupled multiphase circuit with regulator controls.\n\n"
            "**Dynamic stability.** ANDES uses implicit trapezoidal integration for the fault and recovery "
            "on the public Kundur model and calculates small-signal modes of the intact equilibrium.\n\n"
            "**Machine learning.** PyTorch Geometric runs the trained GNN. Checking AC verification "
            "compares its result with a separate power-flow calculation for the proposed operating point."
        )
