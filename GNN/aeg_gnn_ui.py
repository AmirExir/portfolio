"""Streamlit controls for model predictions on AEGLab's active working case."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import json

import streamlit as st

from .aeg_case import DEMO_CASES
from .aeg_gnn import CASES, TARGETS, available_devices, checkpoint_path, compatibility, screen_working_case, working_id
from .aeg_workspace import Workspace
from .model_artifact import load_package


def render_gnn(ws: Workspace, open_demo: Callable[[str], None] | None = None) -> None:
    """Render model availability, compute selection and traceable same-case AC verification."""
    st.subheader("GNN screening")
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
            st.caption("The Transmission screen and Transmission thermal pages run the separate, seeded ACTIVSg2000 benchmarks.")
        return

    st.caption("The GNN uses this feeder’s working load and static-generator schedules. AC verification runs pandapower Newton–Raphson on the CPU with the same edits and study limits.")
    col1, col2 = st.columns(2)
    target = col1.selectbox("Prediction target", tuple(TARGETS), format_func=TARGETS.get, key="aeg_gnn_target")
    devices = available_devices()
    device = col2.selectbox("GNN compute device", tuple(devices), format_func=devices.get, key="aeg_gnn_device")
    verify = st.checkbox("Verify against AC power flow", value=True, key="aeg_gnn_verify")
    path = checkpoint_path(ws.case.case_id, target)
    try:
        model_id = sha256(load_package(path)).hexdigest()
    except (ValueError, OSError) as exc:
        st.error(f"Cannot read the active case checkpoint {path.name}. {exc}")
        return
    config = (working_id(ws), target, device, verify, model_id)
    if st.session_state.get("aeg_gnn_configuration") != config:
        st.session_state.pop("aeg_gnn_result", None)
    if st.button("Run GNN on working case", type="primary", key="aeg_gnn_run"):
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
    st.caption(f"{path.name} · {meta['gnn_device']} · {len(rows):,} equipment records · AC verification {meta['ac_status']}")
    metrics = st.columns(4 if "ac_value" in rows else 2)
    metrics[0].metric("Assessed equipment", int(rows.monitored.sum()))
    metrics[1].metric("GNN violations", int(rows.gnn_violation.sum()))
    if "ac_value" in rows:
        metrics[2].metric("AC violations", int(rows.ac_violation.sum()))
        metrics[3].metric("Missed by GNN", int((rows.ac_violation & ~rows.gnn_violation).sum()))
        error = rows.gnn_minus_ac.abs().mean()
        baseline = (rows.radial_estimate - rows.ac_value).abs().mean()
        false_alarms = int((rows.gnn_violation & ~rows.ac_violation).sum())
        st.caption(f"Mean absolute error across scored equipment was {error:.4g} {delta_unit} for the GNN and {baseline:.4g} {delta_unit} for the radial approximation. The GNN raised {false_alarms} false alarms.")
    if rows.outside_physical_range.any():
        st.warning(f"{int(rows.outside_physical_range.sum())} GNN estimates are physically invalid. Review their AC reference.")
    if result.ac_report is not None:
        for diagnostic in result.ac_report["diagnostics"]:
            st.warning(diagnostic)
        if meta["ac_status"] != "converged":
            st.warning("The AC solve did not return a fully supplied, converged reference. Accuracy is unavailable for this dispatch.")
    st.dataframe(rows.rename(columns={"equipment_id": "Equipment", "radial_estimate": f"Radial ({unit})",
                                      "gnn_estimate": f"GNN ({unit})", "ac_value": f"AC ({unit})",
                                      "monitored": "In study scope", "outside_physical_range": "Invalid estimate",
                                      "gnn_violation": "GNN violation",
                                      "ac_violation": "AC violation", "gnn_minus_ac": f"GNN − AC ({delta_unit})"}),
                 hide_index=True, use_container_width=True)
    with st.expander("Model and study provenance"):
        st.caption("Training used generated dispatches on this fixed topology. Accuracy on a custom schedule must be checked against its AC solution.")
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
