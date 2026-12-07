"""Score a proposed operating point on the public synthetic ACTIVSg2000 network."""
from __future__ import annotations

import hashlib
from importlib import util
import json

import streamlit as st

from GNN.activs_model import TARGET
from GNN import activs_source, predict_activs
from GNN.demo_assets import screen_directory
from GNN.network_screen_link import SEED_HELP, inspect_screen
from GNN.gnn_device_ui import device_picker, show_run_device
from GNN.gnn_comparison import compare_alerts
from GNN.study_results import checkpoint_voltage_evaluation


def clear_result() -> None:
    """Clear the displayed run when its configuration or source changes."""
    st.session_state.pop("activs_screen_result", None)
    st.session_state.pop("activs_screen_config", None)


def render_voltage(*, embedded: bool = False) -> None:
    """Render the case-specific screen on the app page or within the AEGLab study desk."""
    (st.subheader if embedded else st.title)("Transmission voltage screening")
    st.write("Score a seeded operating point on ACTIVSg2000, a public synthetic 2,000-bus transmission case. "
             "The classifier uses an intact AC reference, the proposed schedule and network topology.")
    directory = screen_directory("ieee")
    checkpoint = directory / "activsg2000-prior-voltage.gmodel"
    source = directory / "case_ACTIVSg2000.m"
    if not (checkpoint.is_file() and source.is_file()):
        clear_result()
        st.info(f"Place the validated {checkpoint.name} and {source.name} in {directory}. "
                "GNN_STUDY_DIR sets the parent directory. The source and checkpoint commands are in GNN/ERCOT_CRITERIA.md.")
        return
    try:
        case_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        model_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if case_hash != activs_source.SOURCE_SHA256:
            raise ValueError("The case SHA-256 differs from the pinned public MATPOWER case.")
    except (OSError, ValueError) as exc:
        clear_result()
        st.error(f"Cannot use the local study files. {exc}")
        return
    if util.find_spec("pandapower") is None:
        clear_result()
        st.error("Install GNN/requirements-ac.txt in the Streamlit environment to run the transmission screen.")
        return

    evidence = directory / "replay" / f"{checkpoint.stem}.json"
    if evidence.is_file():
        try:
            held_out = checkpoint_voltage_evaluation(json.loads(evidence.read_text(encoding="utf-8")), case_hash, model_hash)
            st.caption(f"On {held_out['Test cases']} held-out cases in {held_out['Test groups']} operating groups, "
                       f"this checkpoint detected {held_out['True positives']:,} of {held_out['Actual positives']:,} "
                       f"AC voltage excursions, missed {held_out['False negatives']:,} and raised "
                       f"{held_out['False positives']:,} false alerts.")
        except (KeyError, TypeError, OSError, ValueError) as exc:
            st.warning(f"Saved evaluation unavailable for this checkpoint. {exc}")

    inputs = st.columns(3)
    seed = inputs[0].number_input("Operating-point seed", min_value=0, value=12345, step=1, help=SEED_HELP)
    index = inputs[1].number_input("Scenario index", min_value=0, value=0, step=1)
    condition = inputs[2].selectbox("Study condition", ["intact", "line-open"])
    bounds = TARGET["intact_limits_pu" if condition == "intact" else "post_opening_limits_pu"]
    st.caption(f"Screen buses above {TARGET['nominal_kv_exclusive_min']:g} kV for voltage outside "
               f"{bounds[0]:.2f}–{bounds[1]:.2f} pu, with {TARGET['comparison_tolerance_pu']:.0e} pu numerical tolerance. "
               "The score is uncalibrated. The model's validation cutoff determines the flag.")
    verify = st.checkbox("Verify against AC power flow", value=embedded,
                         help="Solve the proposed operating point and check convergence, supply and slack capability.")
    device = device_picker('tx_voltage_compute')
    config = (str(directory), case_hash, model_hash, seed, index, condition, verify, device)
    if st.session_state.get("activs_screen_config") != config:
        clear_result()
    if st.button("Run transmission screen", type="primary"):
        clear_result()
        try:
            with st.spinner("Preparing the intact reference and scoring monitored buses…"):
                scored = predict_activs.predict(checkpoint, source, int(seed), int(index), condition, verify_ac=verify, device=device)
            if set(scored.model_sha256) != {model_hash} or set(scored.source_case_sha256) != {case_hash}:
                raise ValueError("The selected study files changed during the run. Run the screen again.")
            st.session_state["activs_screen_result"] = scored
            st.session_state["activs_screen_config"] = config
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            st.error(f"Transmission screening failed. {exc}")

    if "activs_screen_result" in st.session_state:
        rows = st.session_state["activs_screen_result"]
        inspect_screen("activsg2000", "transmission_voltage", seed, index, embedded=embedded)
        show_run_device(rows)
        first = rows.iloc[0]
        predicted = rows.predicted_voltage_violation
        columns = st.columns(3)
        columns[0].metric("Monitored buses", f"{len(rows):,}")
        columns[1].metric("Predicted violations", int(predicted.sum()))
        columns[2].metric("Validation cutoff", f"{first.validation_cutoff:.4f}")
        st.caption(f"Group membership: {first.training_group_membership}.")
        if condition == "line-open":
            st.write(f"Opened source MATPOWER branch row (1-based): {int(first.opened_matpower_branch_row_1based)}")
        fields = {"source_bus_id": "Source bus", "nominal_kv": "Nominal voltage (kV)",
                  "prior_intact_voltage_pu": "Intact reference (pu)", "uncalibrated_violation_score": "GNN score",
                  "predicted_voltage_violation": "Predicted violation"}
        filters = {"All monitored buses": slice(None), "Predicted violations": predicted}
        status = first.verification_status
        if status == "solved_within_study_acceptance":
            actual = rows.verified_voltage_violation
            false_alerts, missed = predicted & ~actual, ~predicted & actual
            st.subheader("AC comparison")
            st.caption("The proposed operating point converged with complete bus voltages and slack P/Q inside the study limits.")
            st.caption(f"This dispatch · {compare_alerts(predicted, actual).score_summary()}")
            for col, label, count in zip(st.columns(4), ["AC violations", "True positives", "False alerts", "Missed violations"],
                                         [actual.sum(), (predicted & actual).sum(), false_alerts.sum(), missed.sum()]):
                col.metric(label, int(count))
            fields.update(verified_voltage_pu="Verified voltage (pu)", verified_voltage_violation="AC violation")
            filters.update({"False alerts": false_alerts, "Missed violations": missed})
        elif status == "not_requested":
            st.info("AC verification was not requested for this operating point.")
        else:
            st.warning(f"AC verification did not meet study acceptance: {status.replace('_', ' ')}. "
                       "Error counts are unavailable for this operating point.")
        subset = st.selectbox("Show buses", list(filters))
        st.dataframe(rows.loc[filters[subset], list(fields)].rename(columns=fields), hide_index=True, use_container_width=True)
        with st.expander("Source evidence"):
            st.text(f"Model SHA-256: {model_hash}\nSource case SHA-256: {case_hash}\nScored at: {first.scored_at_utc}")
        st.download_button("Download all monitored bus predictions", rows.to_csv(index=False, float_format="%.17g"),
                           file_name=f"activsg2000-{seed}-{index}-{condition}.csv", mime="text/csv")
