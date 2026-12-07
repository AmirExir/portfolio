"""Landing view for published screening benchmarks and the interactive solver routes."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

if __package__:
    from .study_charts import alarm_rates
else:
    from study_charts import alarm_rates


PROJECT = Path(__file__).resolve().parent
SNAPSHOT = PROJECT.parent / "assets" / "data" / "gnn-study.json"


def show_benchmark() -> None:
    """Display the selected published benchmark with AC-labeled alert counts and metrics."""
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
        hits, false, misses = table["True positives"], table["False positives"], table["False negatives"]
        denominator = 2 * hits + false + misses
        table["Violation F1"] = (2 * hits / denominator.where(denominator.gt(0))).round(4)
        table["Accuracy (%)"] = (100 * (hits + table["tn"]) / table["observations"]).round(3)
        st.dataframe(table[["Method", "Violation F1", "Accuracy (%)", "True positives", "False positives", "False negatives"]],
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
