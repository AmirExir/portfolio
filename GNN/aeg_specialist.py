"""Session-scoped stability and EMT studies for the Streamlit workspace."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .aeg_andes_worker import andes_python, checked_trace, live_stability
from .aeg_emt import MAX_BYTES, project_catalog, project_run_inputs, read_channels, run_project, verify_pscad_assets
from .aeg_dynamic_event import DynamicFault, read_psse_event
from .aeg_model_set import ModelSet, dyr_inventory
from .case_exchange import circuit_neighborhood

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "GNN/demo/dynamics"


def specialist_command(command: str) -> str:
    """Apply a chat action only when the user has identified the separate dynamic study."""
    words = command.casefold()
    if words == "run kundur stability":
        st.session_state.pop("aeg_live_kundur", None)
        st.session_state["aeg_live_kundur"] = live_stability()
        return "Completed the 10-bus Kundur fault and intact-equilibrium modes. Open Dynamics → Kundur two-area benchmark to see the live result."
    if words.startswith("run pscad project "):
        selected = words.removeprefix("run pscad project ").strip()
        catalog = project_catalog()
        matches = [k for k in catalog if k.casefold() == selected]
        if len(matches) != 1:
            return "Choose an installed project name: " + (", ".join(catalog) or "no native PSCAD projects configured on this host.")
        choice = matches[0]
        st.session_state.pop("aeg_live_emt", None)
        st.session_state["aeg_live_emt"] = (choice, run_project(catalog[choice]))
        return f"Completed the native PSCAD project {choice}. Its checked waveforms are under EMT → PSCAD project or channels."
    if words in ("run emt", "run pscad"):
        return ("Open EMT → PSCAD project or channels and select a configured project before running. "
                f"This host has {len(project_catalog())} configured native projects.")
    return ("Choose the dynamic case. Use “run Kundur stability” for the ten-bus example, "
            "or open matching RAW and DYR files under Dynamics.")


def _dynamic_result(report: dict, data: bytes, key: str) -> None:
    trace = checked_trace(report, data)
    event = report["event"]
    st.write(f"ANDES {report['versions']['andes']} · bus {event['bus']} fault from {event['applied_s']:g} to "
             f"{event['cleared_s']:g} s · {len(trace):,} samples through {trace.time_s.iloc[-1]:g} s")
    groups = {"Bus voltage": {col: col.removeprefix("bus_").removesuffix("_vm_pu") for col in trace if col.endswith("_vm_pu")}}
    units = {"Bus voltage": "pu"}
    for column, meta in report.get("state_channels", {}).items():
        groups.setdefault(meta["quantity"], {})[column] = meta["label"]
        units[meta["quantity"]] = meta["unit"]
    quantity = (st.radio("Output quantity", list(groups), horizontal=True, key=key+"_quantity")
                if len(groups) > 1 else "Bus voltage")
    labels = groups[quantity]
    unit = units[quantity]
    preferred = f"bus_{event['bus']}_{'vm_pu' if quantity == 'Bus voltage' else 'va_deg'}"
    defaults = [preferred if preferred in labels else next(iter(labels))]
    pick = st.multiselect("Voltage channels (pu)" if quantity == "Bus voltage" else f"{quantity} channels ({unit})",
                          list(labels), format_func=lambda name: "Bus " + labels[name] if quantity == "Bus voltage" else labels[name],
                          default=defaults, key=key+"_channels_"+quantity)
    if pick:
        fig = go.Figure()
        for column in pick:
            label = "Bus " + labels[column] if quantity == "Bus voltage" else labels[column]
            fig.add_scatter(x=trace.time_s, y=trace[column], name=label, mode="lines", line=dict(width=2))
        fig.add_vrect(x0=event["applied_s"], x1=event["cleared_s"], fillcolor="#d98b44", opacity=.20,
                      line_width=0, annotation_text="Fault", annotation_position="top right")
        fig.update_layout(xaxis_title="Time (s)", yaxis_title=f"{quantity} ({unit})", hovermode="x unified",
                          height=310, margin=dict(t=20, r=10, b=8, l=5), legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True, key=key+"_trajectory")
        if quantity in ("Bus angle", "Rotor angle"):
            st.caption("Electrical angles in degrees, in the ANDES synchronously rotating network reference frame.")
        with st.expander("Channel readings"):
            samples = pd.DataFrame({"Channel": [labels[column] for column in pick],
                                    f"First sample ({unit})": trace[pick].iloc[0].to_numpy(),
                                    f"Minimum ({unit})": trace[pick].min().to_numpy(),
                                    f"Maximum ({unit})": trace[pick].max().to_numpy(),
                                    f"Final sample ({unit})": trace[pick].iloc[-1].to_numpy()})
            st.dataframe(samples, hide_index=True, use_container_width=True)
    st.write("Post-fault recovery at buses above 100 kV")
    if report.get("recovery_window_complete", True):
        st.dataframe(pd.DataFrame(report["recovery"]), hide_index=True)
    else:
        st.info("This run ends less than 10 s after clearing. The full recovery window is unassessed.")
    counts = report["eigenvalue_counts"]
    tolerance = report.get("eigenvalue_real_tolerance_per_s")
    st.write("Intact-equilibrium eigenanalysis")
    st.caption(f"Real parts across all poles · {counts['positive_real']} positive, {counts['zero_real']} near zero, "
               f"{counts['negative_real']} negative." +
               (f" Zero tolerance ±{tolerance:g} s⁻¹." if tolerance is not None else ""))
    if counts["positive_real"]:
        st.warning("The positive-real pole count indicates a growing perturbation at the intact equilibrium.")
    st.write("Oscillatory modes from 0.2 through 2 Hz")
    st.dataframe(pd.DataFrame(report["modes"]), hide_index=True)
    initial = report.get("initial_ac", {})
    swing = pd.DataFrame(initial.get("swing", []))
    if not swing.empty and not swing.within_declared_bounds.all():
        st.warning("The pre-event swing injection is outside a declared generator limit.")
    with st.expander("Initial power flow and dynamic load assumptions"):
        fractions = report.get("dynamic_load_fraction")
        if fractions:
            st.write(f"Machine frequency · {report['machine_frequency_hz']:g} Hz")
            st.dataframe(pd.DataFrame({
                "Load component": ["Active power", "Reactive power"],
                "Constant power (%)": [100 * fractions[k] for k in ("p2p", "q2q")],
                "Constant current (%)": [100 * fractions[k] for k in ("p2i", "q2i")],
                "Constant impedance (%)": [100 * fractions[k] for k in ("p2z", "q2z")],
            }), hide_index=True)
        if not swing.empty:
            st.write("Swing injection at the pre-event operating point")
            st.dataframe(swing.rename(columns={"bus_id": "Bus", "device_id": "Device", "p_mw": "P (MW)",
                         "q_mvar": "Q (Mvar)", "min_p_mw": "Min P (MW)", "max_p_mw": "Max P (MW)",
                         "min_q_mvar": "Min Q (Mvar)", "max_q_mvar": "Max Q (Mvar)",
                         "within_declared_bounds": "Within declared limits"}), hide_index=True)
        delta = initial.get("max_abs_delta_from_raw_vm_pu")
        if delta is not None:
            st.caption(f"Largest pre-event voltage magnitude difference from the RAW starting state · {delta:.6g} pu")
        if not initial and fractions is None:
            st.caption("This earlier run did not record dynamic load composition or pre-event swing measurements.")
    st.caption("Source case SHA-256 · " + report["case_sha256"])
    full = bool(report.get("state_channels"))
    st.download_button("Download dynamic channels (CSV)" if full else "Download voltage trajectories (CSV)", data,
                       "dynamic_channels.csv" if full else "bus_voltages.csv", "text/csv", key=key+"_csv")
    st.download_button("Download stability report (JSON)", json.dumps(report, indent=2), "stability.json",
                       "application/json", key=key+"_json")


def _kundur() -> None:
    st.caption("Independent public ten-bus Kundur two-area system. The source includes four machines, exciters and governors.")
    if st.button("Run Kundur fault and eigenanalysis", disabled=not andes_python(),
                 help="Use the configured ANDES environment to calculate a new Kundur fault trajectory and intact-system modes."):
        st.session_state.pop("aeg_live_kundur", None)
        with st.spinner("Running ANDES time-domain and modal analyses…"):
            st.session_state["aeg_live_kundur"] = live_stability()
    if "aeg_live_kundur" in st.session_state:
        st.subheader("Live Kundur result")
        report, data = st.session_state["aeg_live_kundur"]
    else:
        st.subheader("Recorded Kundur result")
        if not andes_python():
            st.caption("The recorded benchmark is available on this server. Live runs require the optional ANDES installation.")
        report = json.loads((RECORDED / "kundur.json").read_text(encoding="utf-8"))
        data = gzip.decompress((RECORDED / "kundur.csv.gz").read_bytes())
    with st.expander("Kundur buses and model inventory", expanded=True):
        left, right = st.columns(2)
        left.dataframe(pd.DataFrame(report["initial_ac"]["buses"]).rename(columns={"bus_id": "Bus", "vm_pu": "Initial V (pu)",
                       "angle_degree": "Initial angle (°)"}), hide_index=True, use_container_width=True)
        right.dataframe(pd.DataFrame(report["inventory"].items(), columns=["Source model", "Count"]),
                        hide_index=True, use_container_width=True)
    _dynamic_result(report, data, "aeg_kundur")


def warn_original_study(base_hashes: set[str]) -> None:
    """Identify working edits on a matching case before an original-file dynamics study."""
    doc = st.session_state.get("aeg_native_document")
    ws = st.session_state.get("aeg_workspace")
    if doc is None and ws and ws.case.source_sha256 in base_hashes:
        dirty = ws.change_count
    elif getattr(doc, "report", {}).get("source_file_sha256") in base_hashes:
        dirty = len(doc.edits)
    else:
        return
    if dirty:
        st.warning(f"The matching case has {dirty} working edit(s). This study reads the original case files. "
                   "Save and reopen the edited case with matching dynamics to study those changes.")


def _dynamic_network(tables: dict, bus: int, dyr: bytes) -> None:
    """Draw the disturbance bus and source circuits from this dynamic model."""
    buses = pd.DataFrame([dict(bus_id=int(r[0]), name=r[1], nominal_kv=float(r[2])) for r in tables["bus"]])
    branches = [dict(from_bus=int(r[0]), to_bus=int(r[1]), circuit_id=r[2], kind="Line", in_service=int(r[13]) == 1)
                for r in tables["branch"]]
    branches.extend(dict(from_bus=int(r[0]), to_bus=int(r[1]), circuit_id=r[3], kind="Transformer", in_service=int(r[11]) == 1)
                    for r in tables["transformer"][::4])
    graph, _, _ = circuit_neighborhood(buses, pd.DataFrame(branches), bus)
    with st.expander("Dynamic network and machine models", expanded=True):
        drawing, devices = st.columns([1.25, 1])
        drawing.graphviz_chart(graph, use_container_width=True)
        devices.caption(f"Source dynamic case · {len(buses):,} buses · {len(branches):,} circuits")
        devices.dataframe(pd.DataFrame(dyr_inventory(dyr))[["bus", "id_field", "model"]].rename(
            columns={"bus": "Bus", "id_field": "Machine ID", "model": "DYR model"}), hide_index=True, use_container_width=True)


def _dynamic_inputs(group: ModelSet) -> None:
    st.dataframe(pd.DataFrame(group.records)[["filename", "role", "bytes"]], hide_index=True, use_container_width=True)
    if group.models:
        st.markdown("**Attached dynamics records**")
        st.dataframe(pd.DataFrame(group.models), hide_index=True, use_container_width=True)


def _pair(model_set: ModelSet | None = None) -> None:
    from .aeg_dynamic_case import INTERACTIVE_BUS_LIMIT, _check_dynamic_raw, check_interactive_size, validate_dyr
    st.caption("Positive-sequence stability uses the original RAW/DYR operating point. Supported models are "
               f"GENROU, GENCLS, EXDC2 and TGOV1, up to {INTERACTIVE_BUS_LIMIT} buses interactively.")
    if model_set is not None:
        raw_names, dyr_names = model_set.names(".raw"), model_set.names(".dyr")
        if model_set.names(".dll") or model_set.names(".snp"):
            _dynamic_inputs(model_set)
            st.info("This set includes a native library or snapshot. Use its matching PSS®E environment to study those dynamics.")
            return
        if len(raw_names) != 1 or len(dyr_names) != 1:
            _dynamic_inputs(model_set)
            st.info("Select one matching PTI 32/33 RAW and DYR to run this study in ANDES.")
            return
        names = [raw_names[0], dyr_names[0]]
        data = tuple(model_set.data[n] for n in names)
    else:
        raw = st.file_uploader("Dynamic study base (PTI 32/33 RAW)", type="raw")
        dyr = st.file_uploader("Matching machine and control models (DYR)", type="dyr")
        if not raw or not dyr:
            return
        if max(raw.size, dyr.size) > 8 * 1024**2:
            raise ValueError("Each input is limited to 8 MiB.")
        names = [raw.name, dyr.name]
        data = (raw.getvalue(), dyr.getvalue())
    from .raw_interchange import _source_records
    info, tables = _source_records(data[0])
    _check_dynamic_raw(tables)
    try:
        validate_dyr(data[1], {(int(r[0]), r[1].strip()) for r in tables["generator"]})
    except ValueError:
        if model_set is not None:
            _dynamic_inputs(model_set)
        raise
    check_interactive_size(len(tables["bus"]))
    st.caption("Matched inputs · " + " + ".join(names))
    recorded = json.loads((RECORDED / "three_bus.json").read_bytes())
    fingerprints = tuple(hashlib.sha256(content).hexdigest() for content in data)
    exact_example = fingerprints == (recorded["case_sha256"], recorded["dyr_sha256"])
    runtime = andes_python()
    buses = [int(r[0]) for r in tables["bus"]]
    attached = model_set.names(".idv") + model_set.names(".py") if model_set else []
    scope = "_".join(fingerprints)
    st.markdown("**Disturbance**")
    label = st.radio("Dynamic event source", ["Fault controls", "PSS®E event file"], horizontal=True,
                     index=int(bool(attached)), key=f"aeg_dynamic_event_{scope}_{model_set.identity if attached else ''}")
    event_name, event_hash = None, None
    if label == "PSS®E event file":
        if attached:
            event_name = attached[0]
            content = model_set.data[event_name]
        else:
            upload = st.file_uploader("Single-fault PSS®E IDV or Python event", type=["idv", "py"], key=f"aeg_event_upload_{scope}",
                                      help="Reads five supported numeric commands. An uploaded Python file is treated as text.")
            if upload is None:
                st.download_button("Example dynamic IDV", (RECORDED.parent / "psse/three_bus.idv").read_bytes(),
                                   "three_bus.idv", "text/plain")
                st.download_button("Example psspy event", (RECORDED.parent / "psse/three_bus_event.py.txt").read_bytes(),
                                   "three_bus_event.py", "text/plain")
                _dynamic_network(tables, int(tables["bus"][0][0]), data[1])
                return
            if upload.size > 64 * 1024:
                raise ValueError("Choose an event file up to 64 KiB.")
            content, event_name = upload.getvalue(), upload.name
        event = read_psse_event(event_name, content, info["base_mva"], set(buses))
        event_hash = hashlib.sha256(content).hexdigest()
        st.caption(f"Event file · {event_name} · numerical event interpreted on the {info['base_mva']:g} MVA RAW base")
    else:
        cols = st.columns(2)
        bus = cols[0].selectbox("Fault bus", buses, index=buses.index(recorded["event"]["bus"]) if exact_example else 0,
                                key=f"aeg_dynbus_{scope}")
        duration = cols[1].number_input("Fault duration (s)", min_value=0.01, max_value=0.5, value=0.1, step=0.01,
                                        help="Time between applying and clearing the three-phase fault.")
        with st.expander("Event timing and fault impedance"):
            cols = st.columns(2)
            start = cols[0].number_input("Apply fault at (s)", min_value=0.001, max_value=29.98, value=1., format="%.3f")
            stop = cols[1].number_input("Simulation end (s)", min_value=0.02, max_value=30., value=12.)
            rf = cols[0].number_input("Fault resistance (pu)", min_value=0., value=0., format="%.6f")
            xf = cols[1].number_input("Fault reactance (pu)", min_value=0., value=0.0001, format="%.6f")
        event = DynamicFault(bus, start, start + duration, stop, rf, xf)
        event.validate(set(buses))
    st.caption(f"Apply ABC fault at bus {event.bus} at {event.start_s:g} s · clear to the intact network at "
               f"{event.clear_s:g} s · stop at {event.stop_s:g} s · fault R {event.rf_pu:g}, X {event.xf_pu:g} pu.")
    _dynamic_network(tables, event.bus, data[1])
    identity = (*fingerprints, event, tuple(names), event_name, event_hash)
    warn_original_study({identity[0]})
    if st.button("Run uploaded dynamic study", disabled=not runtime,
                 help="Start a fresh ANDES simulation using the matched original RAW/DYR and selected disturbance."):
        st.session_state.pop("aeg_live_pair", None)
        with st.spinner("Solving the uploaded dynamic study…"):
            report, csv_bytes = live_stability(data, bus=event.bus, duration=event.clear_s-event.start_s,
                                               start_s=event.start_s, stop_s=event.stop_s, rf_pu=event.rf_pu, xf_pu=event.xf_pu)
            report["source_files"] = names
            if event_name is not None:
                event_format = "IDV" if event_name.lower().endswith(".idv") else "psspy literal source"
                report["event_input"] = {"format": f"PSS®E {event_format} single balanced fault", "filename": event_name,
                                         "sha256": event_hash, "time_channel_sampling": "ANDES integration steps"}
            st.session_state["aeg_live_pair"] = (identity, report, csv_bytes)
    saved = st.session_state.get("aeg_live_pair")
    if saved and saved[0] == identity:
        st.subheader("Live dynamic result")
        _dynamic_result(saved[1], saved[2], "aeg_pair_" + identity[0][:12] + identity[1][:12])
    elif (exact_example and event_name is None and
          event == DynamicFault(recorded["event"]["bus"], recorded["event"]["applied_s"], recorded["event"]["cleared_s"],
                                recorded["simulation"]["run_horizon_s"], recorded["event"]["rf_pu"], recorded["event"]["xf_pu"])):
        st.subheader("Recorded three-bus result")
        st.caption("Previously solved with these exact RAW and DYR inputs and fault settings.")
        _dynamic_result(recorded, gzip.decompress((RECORDED / "three_bus.csv.gz").read_bytes()), "aeg_recorded_three_bus")
    if not runtime:
        st.caption("A fresh simulation with changed event settings requires the optional ANDES worker on this host.")


def _channels(meta: dict, frame: pd.DataFrame, key: str) -> None:
    labels = {f"PGB_{r['number']}": f"{r['number']} · {r['description']} ({r['unit'] or 'unit unspecified'})"
              for r in meta["channels"]}
    st.write(f"{meta['samples']:,} samples · {meta['first_time_s']:g}–{meta['last_time_s']:g} s · {len(labels)} channels")
    selected = st.selectbox("EMT channel", list(labels), format_func=labels.get, key=key+"_channel")
    st.line_chart(frame, x="time_s", y=selected, x_label="Time (s)", y_label=labels[selected])
    st.download_button("Download EMT channels (CSV)", frame.to_csv(index=False), "emt_channels.csv", "text/csv", key=key+"_csv")
    st.download_button("Download channel index and provenance (JSON)", json.dumps(meta, indent=2), "emt_channels.json",
                       "application/json", key=key+"_json")


def show_emt(document: Any = None, *, group: ModelSet | None = None) -> None:
    """Run a configured native project or inspect an existing waveform file set."""
    catalog = {}
    dependencies_ready = True
    try:
        verify_pscad_assets(group)
    except ValueError as exc:
        dependencies_ready = False
        st.warning(str(exc))
    else:
        if document is None:
            catalog = project_catalog()
        else:
            from .aeg_emt import matching_project_catalog
            catalog = matching_project_catalog(document)
    st.write("Native PSCAD execution")
    if catalog:
        scope = (document.digest, tuple(document.edits.items()), group.identity if group else None) if document else None
        saved = st.session_state.get("aeg_live_emt")
        source = list(catalog)
        choice = st.selectbox("Configured EMT project", source, index=source.index(saved[0]) if saved and saved[0] in source else 0)
        try:
            inputs = project_run_inputs(catalog[choice], group)
        except (OSError, ValueError) as exc:
            inputs = None
            st.warning(f"Project inputs unavailable. {exc}")
        if inputs is not None:
            libraries = " → ".join(p for p, _ in inputs.libraries) or "No external project libraries"
            st.caption(f"Registered project libraries in load order · {libraries}")
        if st.button("Run native PSCAD project", disabled=inputs is None,
                     help="Run the registered project and dependencies on the configured licensed Windows PSCAD host."):
            st.session_state.pop("aeg_live_emt", None)
            with st.spinner("Building and running the selected PSCAD project…"):
                try:
                    result = run_project(catalog[choice], document=document, inputs=inputs)
                except (ValueError, RuntimeError, OSError, KeyError) as exc:
                    st.error(f"PSCAD run failed. {exc}")
                else:
                    st.session_state["aeg_live_emt"] = (choice, result, scope)
        run = st.session_state.get("aeg_live_emt")
        if (run and run[0] == choice and (run[2] if len(run) > 2 else None) == scope
                and inputs is not None and inputs.matches_report(run[1][0])):
            _channels(*run[1], key="aeg_native_emt_"+choice)
    elif dependencies_ready and document is not None:
        st.info("To run this working project, register its matching original and required libraries on a licensed Windows PSCAD host. "
                "This host has no matching configured project.")
    elif dependencies_ready:
        st.info("Native EMT execution requires a configured licensed Windows PSCAD host and project.")
    st.write("Inspect a completed PSCAD run")
    st.caption("Select the channel index (.inf) and all matching ASCII output blocks (.out) from one run. For binary .psout, export legacy ASCII first.")
    uploads = st.file_uploader("EMT channel files", type=["inf", "out"], accept_multiple_files=True)
    if uploads:
        if sum(f.size for f in uploads) > MAX_BYTES or len({f.name.casefold() for f in uploads}) != len(uploads):
            raise ValueError("Use unique filenames up to 32 MiB in total.")
        identity = tuple((f.name, f.file_id) for f in uploads)
        saved = st.session_state.get("aeg_import_emt")
        if not saved or saved[0] != identity:
            result = read_channels({f.name: f.getvalue() for f in uploads})
            st.session_state["aeg_import_emt"] = (identity, result)
        st.caption("Imported channel output")
        _channels(*st.session_state["aeg_import_emt"][1], key="aeg_imported_channels")


def show_specialist_studies(case: Any) -> None:
    """Launch or inspect an explicitly identified study and render session-local outputs."""
    st.subheader("Stability & EMT")
    st.caption(f"Active steady-state model · {case.name}. Each study below identifies its own model and event. "
               "Uploaded files are processed by this Streamlit server.")
    selection = st.radio("Study engine and source", ["Kundur fault", "RAW + DYR fault", "Free EMT", "PSCAD EMT"], horizontal=True)
    import csv
    try:
        if selection == "Free EMT":
            from .aeg_free_emt import show_free_emt
            show_free_emt()
        elif selection == "RAW + DYR fault":
            group = st.session_state.get("aeg_model_set")
            _pair(group if group is not None and group.family == "PSS®E" and group.names(".dyr") else None)
        elif selection == "PSCAD EMT":
            show_emt()
        else:
            _kundur()
    except (ValueError, RuntimeError, OSError, KeyError, IndexError, csv.Error) as exc:
        st.error(f"Study unavailable. {exc}")
