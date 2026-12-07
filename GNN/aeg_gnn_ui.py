"""Streamlit controls for model predictions on AEGLab's active working case."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import json

import streamlit as st

from .aeg_case import DEMO_CASES
from .aeg_gnn import CASES, TARGETS, available_devices, checkpoint_path, compatibility, screen_working_case, working_id
from .aeg_workspace import Workspace
from .gnn_comparison import compare_alerts
from .study_charts import verified_feeder_plot
from .model_artifact import load_package


GRAPH_STUDIES = ("Working case", "Feeder dispatch", "Transmission voltage", "Transmission thermal")


def _open_prediction(ws: Workspace, target: str, equipment: str | None = None) -> None:
    # Both checkpoints score the intact working base dispatch. Preserve all saved outage studies.
    ws.selected_report = "Base case" if "Base case" in ws.reports else None
    if equipment is not None:
        ws.execute("focus", equipment_id=equipment)
        ws.execute("grow")
    st.session_state[f"aeg_meter_gnn_{target}"] = True
    st.session_state.aeg_pending_section = "One-line & atlas"


def render_gnn(ws: Workspace, open_demo: Callable[[str], None] | None = None) -> None:
    """Run the working feeder or an explicitly selected, independent checkpoint study."""
    requested = st.session_state.pop("aeg_pending_graph_study", None)
    if requested in GRAPH_STUDIES:
        st.session_state.aeg_graph_study = requested
    elif "aeg_graph_study" not in st.session_state:
        st.session_state.aeg_graph_study = st.session_state.get("aeg_last_graph_study", GRAPH_STUDIES[0])
    scope = st.radio("Graph study", GRAPH_STUDIES, horizontal=True, key="aeg_graph_study",
                     help="Working case uses the open feeder and its setpoints. The other options run independent, reproducible benchmark dispatches.")
    st.session_state.aeg_last_graph_study = scope
    if scope == "Working case":
        _working_screen(ws, open_demo)
        return
    st.caption(f"Independent public dispatch study · working case remains {ws.case.name}")
    if scope == "Feeder dispatch":
        from .feeder_screen_ui import render_feeder
        render_feeder(embedded=True)
    elif scope == "Transmission voltage":
        from .transmission_voltage_ui import render_voltage
        render_voltage(embedded=True)
    else:
        from .transmission_thermal_ui import render_thermal
        render_thermal(embedded=True)


def _working_screen(ws: Workspace, open_demo: Callable[[str], None] | None) -> None:
    st.subheader("Working-case graph inference")
    mismatch = compatibility(ws)
    if mismatch:
        st.session_state.pop("aeg_gnn_result", None)
        st.info(mismatch)
        st.caption("AC power flow and contingency studies use pandapower on the CPU. A GNN screen needs weights trained for the active network and inputs.")
        if open_demo and ws.case.case_id not in CASES:
            c1, c2 = st.columns(2)
            for col, case in zip((c1, c2), CASES, strict=True):
                if col.button(f"Open {DEMO_CASES[case]}", key=f"aeg_gnn_demo_{case}"):
                    open_demo(case)
        if ws.case.case_id == "activsg2000":
            st.caption("Choose Transmission voltage or Transmission thermal above for the seeded ACTIVSg2000 study.")
        return

    st.caption(f"{ws.case.name} · GraphSAGE correction to a radial power-flow estimate · {ws.change_count} working edits")
    if ws.selected_report and ws.selected_report != "Base case":
        st.info(f"The diagram displays {ws.selected_report}. This model scores the working base dispatch on its intact topology.")
    devices = available_devices()
    working_hash = working_id(ws)
    previous = st.session_state.get("aeg_gnn_configuration")
    if previous and previous[0] == working_hash:
        # Streamlit deletes widget state after switching to the one-line or data sheet.
        # Restore the last run's controls so returning to its report keeps the same target.
        st.session_state.setdefault("aeg_gnn_target", previous[1])
        if previous[2] in devices:
            st.session_state.setdefault("aeg_gnn_device", previous[2])
    st.session_state.setdefault("aeg_gnn_verify", previous[3] if previous and previous[0] == working_hash else True)
    col1, col2 = st.columns(2)
    target = col1.selectbox("Prediction target", tuple(TARGETS), format_func=TARGETS.get, key="aeg_gnn_target")
    device = col2.selectbox("GNN compute device", tuple(devices), format_func=devices.get, key="aeg_gnn_device",
                            help="Select the host device for GNN inference. AC verification uses the pandapower CPU solver.")
    verify = st.checkbox("Verify against AC power flow", key="aeg_gnn_verify",
                         help="Solve the same edited base dispatch with pandapower on the CPU.")
    path = checkpoint_path(ws.case.case_id, target)
    try:
        model_id = sha256(load_package(path)).hexdigest()
    except (ValueError, OSError) as exc:
        st.error(f"Cannot read the active case checkpoint {path.name}. {exc}")
        return
    config = (working_hash, target, device, verify, model_id)
    if st.session_state.get("aeg_gnn_configuration") != config:
        st.session_state.pop("aeg_gnn_result", None)
    if st.button("Run GNN on working case", type="primary", key="aeg_gnn_run",
                 help="Predict the selected quantity using the compatible feeder checkpoint and the current working setpoints."):
        st.session_state.pop("aeg_gnn_result", None)
        try:
            with st.spinner("Scoring the working feeder…"):
                result = screen_working_case(ws, target, device, verify_ac=verify)
                if result.metadata["model_sha256"] != model_id:
                    raise ValueError("The model changed during scoring. Run the selected checkpoint again.")
        except (ValueError, RuntimeError, TypeError, ImportError, OSError, KeyError) as exc:
            st.error(f"GNN screen failed on {devices[device]}. {exc}")
            return
        st.session_state.aeg_gnn_configuration = config
        st.session_state.aeg_gnn_result = result
        if result.ac_report is not None:
            ws.reports["Base case"] = result.ac_report
            ws.selected_report = "Base case"
    result = st.session_state.get("aeg_gnn_result")
    if result is None:
        return
    rows, meta = result.rows, result.metadata
    unit = meta["unit"]
    delta_unit = "pu" if target == "voltage" else "percentage points"
    st.caption(f"{path.name} · inference on {devices[device]} ({meta['gnn_device']}) · "
               f"{len(rows):,} equipment records · AC verification {meta['ac_status']}")
    st.button("Open prediction on one-line", icon=":material/account_tree:", key="aeg_gnn_open_prediction",
              on_click=_open_prediction, args=(ws, target))
    metrics = st.columns(4 if "ac_value" in rows else 2)
    metrics[0].metric("Assessed equipment", int(rows.monitored.sum()))
    metrics[1].metric("GNN violations", int(rows.gnn_violation.sum()))
    if "ac_value" in rows:
        metrics[2].metric("AC violations", int(rows.ac_violation.sum()))
        metrics[3].metric("Missed by GNN", int((rows.ac_violation & ~rows.gnn_violation).sum()))
        counts = compare_alerts(rows.gnn_violation, rows.ac_violation)
        st.caption(f"This dispatch · {counts.false_alerts:,} false alarms · {counts.score_summary()}")
        scored = rows.loc[rows.monitored]
        if len(scored):
            error = scored.gnn_minus_ac.abs().mean()
            baseline = (scored.radial_estimate - scored.ac_value).abs().mean()
            st.caption(f"Mean absolute error across assessed equipment · GNN {error:.4g} {delta_unit} · radial approximation {baseline:.4g} {delta_unit}")
            metric = "vm_pu" if target == "voltage" else "loading_percent"
            plot = scored.rename(columns={"equipment_id": "entity_id", "gnn_violation": "point_violation",
                                          "gnn_estimate": f"predicted_{metric}", "ac_value": f"ac_{metric}"})
            limits = (ws.limits.low_pu, ws.limits.high_pu) if target == "voltage" else (ws.limits.thermal_percent,)
            st.plotly_chart(verified_feeder_plot(plot, target, limits=limits), use_container_width=True,
                            key="aeg_working_comparison")

    if rows.outside_physical_range.any():
        st.warning(f"{int(rows.outside_physical_range.sum())} GNN estimates are physically invalid. Review their AC reference.")
    if result.ac_report is not None:
        for diagnostic in result.ac_report["diagnostics"]:
            st.warning(diagnostic)
        if meta["ac_status"] != "converged":
            st.warning("The AC solve did not return a fully supplied, converged reference. Accuracy is unavailable for this dispatch.")
    grid = st.dataframe(rows.rename(columns={"equipment_id": "Equipment", "radial_estimate": f"Radial ({unit})",
                                      "gnn_estimate": f"GNN ({unit})", "ac_value": f"AC ({unit})",
                                      "monitored": "In study scope", "outside_physical_range": "Invalid estimate",
                                      "gnn_violation": "GNN violation",
                                      "ac_violation": "AC violation", "gnn_minus_ac": f"GNN − AC ({delta_unit})"}),
                 hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row",
                 key=f"aeg_gnn_equipment_{meta['working_case_sha256']}_{target}")
    selected = grid.selection.rows
    if selected:
        uid = rows.iloc[selected[0]].equipment_id
        st.button(f"Locate {uid} on one-line", icon=":material/account_tree:", on_click=_open_prediction,
                  args=(ws, target, uid))
    with st.expander("Model and study provenance"):
        st.caption("Training used generated dispatches on this fixed topology. Accuracy on a custom schedule must be checked against its AC solution.")
        st.caption(f"Graph inference plus device transfers · {meta['graph_inference_ms']:.2f} ms. "
                   "This timing excludes input features, checkpoint loading and AC verification.")
        st.json(meta)
    exports = st.columns(2)
    csv = rows.assign(case_id=ws.case.case_id, source_sha256=meta["source_sha256"],
                      working_case_sha256=meta["working_case_sha256"], model_sha256=model_id,
                      target=target, unit=unit, gnn_device=meta["gnn_device"],
                      run_at_utc=meta["run_at_utc"], ac_status=meta["ac_status"])
    stem = f"{ws.case.case_id}-{target}-gnn"
    exports[0].download_button("Download predictions CSV", csv.to_csv(index=False), file_name=stem + ".csv",
                               mime="text/csv", key="aeg_gnn_csv")
    exports[1].download_button("Download run details", json.dumps(meta, indent=2, allow_nan=False),
                               file_name=stem + ".json", mime="application/json", key="aeg_gnn_manifest")
