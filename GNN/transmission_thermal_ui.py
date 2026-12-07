"""Compare intact branch thermal screens on a seeded public ACTIVSg2000 schedule."""
from __future__ import annotations

from hashlib import sha256
from importlib import util
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from GNN import activs_source, predict_activs_thermal
from GNN.demo_assets import screen_directory
from GNN.network_screen_link import SEED_HELP, inspect_screen
from GNN.gnn_device_ui import device_picker, show_run_device
from GNN.gnn_comparison import compare_alerts
from GNN.activs_thermal_features import THERMAL_TARGET
from GNN.model_artifact import load_package


def _residual_checkpoint(directory: Path) -> Path:
    name = "activsg2000-thermal-residual.gmodel"
    local = directory / "thermal" / name
    if local.is_file() or os.environ.get("GNN_STUDY_DIR"):
        return local
    return Path(__file__).resolve().parent / "demo" / "ieee" / "thermal" / name


def render_thermal(*, embedded: bool = False) -> None:
    """Render the case-specific screen on the app page or within the AEGLab study desk."""
    (st.subheader if embedded else st.title)("Transmission thermal screening")
    st.write("Compare GraphSAGE and a base-AC-plus-DC estimate of branch loading on the intact, synthetic "
             "2,000-bus ACTIVSg2000 case. This thermal study varies zonal demand and generator dispatch.")
    directory = screen_directory("ieee")
    checkpoint = directory / "thermal" / "activsg2000-thermal.gmodel"
    residual_path = _residual_checkpoint(directory)
    source = directory / "case_ACTIVSg2000.m"
    state_key = "activs_thermal_screen"
    residual = False
    residual_link = st.query_params.get("study") == "tx-thermal-residual"
    if residual_path.is_file():
        regression_option = "Terminal-flow regression (research)"
        candidates = [regression_option]
        if checkpoint.is_file():
            candidates.insert(0, "Overload classifier")
        default = candidates.index(regression_option) if residual_link else 0
        residual = st.radio("Thermal GNN model", candidates, index=default, horizontal=True, key="tx_thermal_model",
                            help="Regression estimates MW and Mvar at both terminals of every rated branch. "
                                 "The classifier estimates an overload score.") == regression_option
    elif residual_link:
        st.session_state.pop(state_key, None)
        st.warning(f"The requested terminal-flow regression checkpoint is unavailable in this study. "
                   f"Install {residual_path.name} in {residual_path.parent} to run this screen.")
        return
    criterion = (f"An AC overload occurs when the larger terminal MVA exceeds the source continuous rate A "
                 f"by more than {THERMAL_TARGET['tolerance_percentage_points']:.0e} percentage point.")
    if residual:
        checkpoint = residual_path
        st.caption(criterion + " The research model corrects the base AC + incremental DC terminal-power estimate. "
                   "Training covers accepted dispatches on this fixed topology. "
                   "[Paired evaluation and limitations](https://github.com/AmirExir/portfolio/blob/main/GNN/ACTIVS_RESIDUAL.md)")
    else:
        st.caption(criterion + " The GNN score is uncalibrated. Each method's validation cutoff is fixed before scoring.")
    if not (checkpoint.is_file() and source.is_file()):
        st.session_state.pop(state_key, None)
        st.info(f"Place {source.name} in {directory} and {checkpoint.name} in {checkpoint.parent}. "
                "GNN_STUDY_DIR selects the parent of ieee/. Reproduction commands are in GNN/ACTIVS_THERMAL.md.")
        return
    if util.find_spec("pandapower") is None:
        st.session_state.pop(state_key, None)
        st.error("Install GNN/requirements-ac.txt in the Streamlit environment to load the source AC reference.")
        return
    try:
        case_hash = sha256(source.read_bytes()).hexdigest()
        model_hash = sha256(load_package(checkpoint)).hexdigest()
        if case_hash != activs_source.SOURCE_SHA256:
            raise ValueError("Source case SHA-256 differs from the pinned MATPOWER benchmark.")
    except (OSError, ValueError) as exc:
        st.session_state.pop(state_key, None)
        st.error(str(exc))
        return

    seed_col, index_col = st.columns(2)
    seed = int(seed_col.number_input("Thermal operating-point seed", min_value=0, value=890123, step=1, help=SEED_HELP))
    index = int(index_col.number_input("Scenario index", min_value=0, value=1, step=1,
                                       help="Seed 731205, index 152 replays a held-out dispatch with an AC-confirmed branch overload."))
    verify = st.checkbox("Verify proposed dispatch with AC power flow", value=embedded)
    device = device_picker('tx_thermal_compute')
    key = (directory, case_hash, model_hash, residual, seed, index, verify, device)
    if st.session_state.get(state_key, (None,))[0] != key:
        st.session_state.pop(state_key, None)
    if st.button("Run thermal screen", type="primary"):
        st.session_state.pop(state_key, None)
        try:
            with st.spinner("Scoring source branches and checking the requested reference…"):
                if residual:
                    from GNN.predict_activs_residual import predict
                else:
                    predict = predict_activs_thermal.predict
                scored = predict(checkpoint, source, seed, index, verify_ac=verify, device=device)
            if set(scored.source_case_sha256) != {case_hash} or set(scored.model_sha256) != {model_hash}:
                raise ValueError("The selected study files changed during the run. Run the screen again.")
            st.session_state[state_key] = (key, scored)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            st.error(f"Thermal screening failed. {exc}")
    if state_key not in st.session_state:
        return

    rows = st.session_state[state_key][1]
    inspect_screen("activsg2000", "transmission_thermal", seed, index, embedded=embedded)
    show_run_device(rows)
    first = rows.iloc[0]
    operating_point = (f"{len(rows):,} source branches · scheduled demand {first.scheduled_total_demand_mw:,.1f} MW · "
                       f"model group: {first.model_group_membership}")
    if residual:
        st.caption(operating_point + f" · validation screening cutoff {first.gnn_validation_cutoff_percent:.3f}% of rate A. "
                   "The network drawing uses the physical overload limit. Positive terminal MW and Mvar enter the branch.")
    else:
        st.caption(operating_point + f" · GNN alert score ≥ {first.gnn_validation_cutoff:.6f} · "
                   f"validation DC alert ≥ {first.dc_validation_cutoff_percent:.6f}% of rate A")
    accepted = first.verification_status == "accepted"
    if accepted:
        actual = rows.verified_ac_thermal_violation
        st.success(f"AC verification accepted. {int(actual.sum()):,} of {len(rows):,} branches exceeded rate A.")
    elif first.verification_status == "not_requested":
        st.info("AC verification was not requested for this dispatch.")
    else:
        st.warning(f"AC verification rejected this dispatch ({first.verification_status.replace('_', ' ')}). "
                   "False-alert and miss counts require an accepted AC solution.")

    if residual:
        methods = {"GNN, physical limit": rows.gnn_alarm, "GNN, validation cutoff": rows.gnn_validation_alarm,
                   "DC, physical limit": rows.dc_physical_alarm}
        st.caption(f"Negative active-loss diagnostic · {int(rows.gnn_negative_active_loss.sum()):,} of {len(rows):,} "
                   f"passive branches have predicted P from + P to below −{first.negative_loss_tolerance_mw:.2f} MW. "
                   "Verify those terminal powers with AC power flow.")
        if accepted:
            truth = rows.verified_ac_loading_percent
            col1, col2 = st.columns(2)
            col1.metric("GNN loading MAE", f"{(rows.predicted_loading_percent - truth).abs().mean():.3f} pp")
            col2.metric("Base AC + DC loading MAE", f"{(rows.dc_estimated_loading_percent - truth).abs().mean():.3f} pp")
    else:
        methods = {"GNN, validation cutoff": rows.gnn_alarm, "DC, validation cutoff": rows.dc_validation_alarm,
                   "DC, physical limit": rows.dc_physical_alarm}
    filters = {"All source branches": slice(None)}
    if residual:
        filters["Negative active-loss estimate"] = rows.gnn_negative_active_loss
    comparison = []
    for name, flags in methods.items():
        result = {"Method": name, "Alerts": int(flags.sum())}
        filters[f"{name} · alerts"] = flags
        if accepted:
            false_alerts, missed = flags & ~actual, ~flags & actual
            counts = compare_alerts(flags, actual)
            result.update({"True positives": counts.detected, "False alerts": counts.false_alerts,
                           "Missed overloads": counts.missed, "Accuracy": counts.accuracy, "Violation F1": counts.violation_f1})
            filters[f"{name} · false alerts"] = false_alerts
            filters[f"{name} · missed overloads"] = missed
        comparison.append(result)
    st.dataframe(pd.DataFrame(comparison), hide_index=True, use_container_width=True)
    fields = {"matpower_branch_row_1based": "MATPOWER branch row (1-based)", "source_from_bus": "From bus",
              "source_to_bus": "To bus", "source_rate_a_mva": "Rate A (MVA)", "dc_estimated_loading_percent": "DC loading (% rate A)"}
    if residual:
        fields.update(predicted_loading_percent="GNN loading (% rate A)", gnn_alarm="GNN physical overload",
                      gnn_validation_alarm="GNN validation alert", predicted_active_loss_mw="GNN active loss (MW)",
                      gnn_negative_active_loss="Negative active-loss diagnostic")
    else:
        fields.update(dc_physical_alarm="DC physical alert", dc_validation_alarm="DC validation alert",
                      uncalibrated_gnn_violation_score="GNN score", gnn_alarm="GNN alert")
    if accepted:
        fields.update(verified_ac_loading_percent="AC loading (% rate A)", verified_ac_thermal_violation="AC overload")
    if residual:
        if accepted:
            fields["verified_ac_active_loss_mw"] = "AC active loss (MW)"
        for terminal in ("from", "to"):
            for source_prefix, label in (("predicted", "GNN"), ("verified_ac", "AC")):
                if source_prefix == "verified_ac" and not accepted:
                    continue
                for quantity, unit in (("p", "MW"), ("q", "Mvar"), ("s", "MVA")):
                    fields[f"{source_prefix}_{quantity}_{terminal}_{unit.lower()}"] = f"{label} {terminal} ({unit})"
    subset = st.selectbox("Show branches", list(filters))
    st.dataframe(rows.loc[filters[subset], list(fields)].rename(columns=fields), hide_index=True, use_container_width=True)
    target = "thermal-residual" if residual else "thermal"
    st.download_button("Download all branch predictions", rows.to_csv(index=False, float_format="%.17g"),
                       file_name=f"activsg2000-intact-{target}-{seed}-{index}.csv", mime="text/csv")
