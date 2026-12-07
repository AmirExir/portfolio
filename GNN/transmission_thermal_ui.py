"""Compare intact branch thermal screens on a seeded public ACTIVSg2000 schedule."""
from __future__ import annotations

from hashlib import sha256
from importlib import util

import pandas as pd
import streamlit as st

from GNN import activs_source, predict_activs_thermal
from GNN.demo_assets import screen_directory
from GNN.network_screen_link import SEED_HELP, inspect_screen
from GNN.gnn_device_ui import device_picker, show_run_device
from GNN.gnn_comparison import compare_alerts
from GNN.activs_thermal_features import THERMAL_TARGET


def render_thermal(*, embedded: bool = False) -> None:
    """Render the case-specific screen on the app page or within the AEGLab study desk."""
    (st.subheader if embedded else st.title)("Transmission thermal screening")
    st.write("Compare GraphSAGE and a base-AC-plus-DC estimate of branch loading on the intact, synthetic "
             "2,000-bus ACTIVSg2000 case. This thermal study varies zonal demand and generator dispatch.")
    st.caption(f"An AC overload occurs when the larger terminal MVA exceeds the source continuous rate A "
               f"by more than {THERMAL_TARGET['tolerance_percentage_points']:.0e} percentage point. "
               "The GNN score is uncalibrated. Each method's validation cutoff is fixed before scoring.")
    directory = screen_directory("ieee")
    checkpoint = directory / "thermal" / "activsg2000-thermal.gmodel"
    source = directory / "case_ACTIVSg2000.m"
    state_key = "activs_thermal_screen"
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
        model_hash = sha256(checkpoint.read_bytes()).hexdigest()
        if case_hash != activs_source.SOURCE_SHA256:
            raise ValueError("Source case SHA-256 differs from the pinned MATPOWER benchmark.")
    except (OSError, ValueError) as exc:
        st.session_state.pop(state_key, None)
        st.error(str(exc))
        return

    seed_col, index_col = st.columns(2)
    seed = int(seed_col.number_input("Thermal operating-point seed", min_value=0, value=890123, step=1, help=SEED_HELP))
    index = int(index_col.number_input("Scenario index", min_value=0, value=1, step=1))
    verify = st.checkbox("Verify proposed dispatch with AC power flow", value=embedded)
    device = device_picker('tx_thermal_compute')
    key = (directory, case_hash, model_hash, seed, index, verify, device)
    if st.session_state.get(state_key, (None,))[0] != key:
        st.session_state.pop(state_key, None)
    if st.button("Run thermal screen", type="primary"):
        st.session_state.pop(state_key, None)
        try:
            with st.spinner("Scoring source branches and checking the requested reference…"):
                scored = predict_activs_thermal.predict(checkpoint, source, seed, index, verify_ac=verify, device=device)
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
    st.caption(f"{len(rows):,} source branches · scheduled demand {first.scheduled_total_demand_mw:,.1f} MW · "
               f"model group: {first.model_group_membership} · GNN alert score ≥ {first.gnn_validation_cutoff:.6f} · "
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

    methods = {"GNN, validation cutoff": rows.gnn_alarm, "DC, validation cutoff": rows.dc_validation_alarm,
               "DC, physical limit": rows.dc_physical_alarm}
    filters = {"All source branches": slice(None)}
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
              "source_to_bus": "To bus", "source_rate_a_mva": "Rate A (MVA)", "dc_estimated_loading_percent": "DC loading (% rate A)",
              "dc_physical_alarm": "DC physical alert", "dc_validation_alarm": "DC validation alert",
              "uncalibrated_gnn_violation_score": "GNN score", "gnn_alarm": "GNN alert"}
    if accepted:
        fields.update(verified_ac_loading_percent="AC loading (% rate A)", verified_ac_thermal_violation="AC overload")
    subset = st.selectbox("Show branches", list(filters))
    st.dataframe(rows.loc[filters[subset], list(fields)].rename(columns=fields), hide_index=True, use_container_width=True)
    st.download_button("Download all branch predictions", rows.to_csv(index=False, float_format="%.17g"),
                       file_name=f"activsg2000-intact-thermal-{seed}-{index}.csv", mime="text/csv")
