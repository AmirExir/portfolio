"""Session-scoped stability and EMT studies for the Streamlit workspace."""
from __future__ import annotations

import gzip
import hashlib
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .aeg_emt import MAX_BYTES, project_catalog, project_run_inputs, read_channels, run_project, verify_pscad_assets
from .aeg_model_set import ModelSet

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "GNN/demo/dynamics"


def andes_python() -> str | None:
    """Resolve the operator-configured interpreter or the installed ANDES environment."""
    executable = os.getenv("AEGLAB_ANDES_PYTHON")
    if executable:
        # Keep the venv interpreter path, even when its executable is a symlink.
        path = Path(executable).expanduser().absolute()
        return str(path) if path.is_file() and os.access(path, os.X_OK) else None
    return sys.executable if find_spec("andes") else None


def checked_trace(report: dict, data: bytes) -> pd.DataFrame:
    """Verify source digest, sample count and finite declared channels before plotting."""
    if hashlib.sha256(data).hexdigest() != report.get("trace_csv_sha256"):
        raise ValueError("The voltage trajectory checksum does not match the study report.")
    trace = pd.read_csv(io.BytesIO(data))
    expected = {f"bus_{bus['bus_id']}_vm_pu" for bus in report["initial_ac"]["buses"]}
    expected.update(report.get("state_channels", {}))
    expected.add("time_s")
    if len(trace) != report["simulation"]["number_of_samples"] or not expected.issubset(trace.columns):
        raise ValueError("The trajectory does not match the reported sample or channel inventory.")
    if not np.isfinite(trace.loc[:, sorted(expected)].to_numpy(dtype=float)).all():
        raise ValueError("The trajectory contains a nonfinite channel value.")
    return trace


def live_stability(pair: tuple[bytes, bytes] | None = None, *, bus: int = 5, duration: float = 0.1) -> tuple[dict, bytes]:
    """Execute the configured ANDES worker in a fresh study directory with bounded runtime."""
    executable = andes_python()
    if executable is None:
        raise ValueError("Live stability needs the ANDES environment configured on this server.")
    if pair is not None and any(not 0 < len(data) <= 8 * 1024**2 for data in pair):
        raise ValueError("Use a nonempty RAW and DYR file, each up to 8 MiB.")
    with TemporaryDirectory(prefix="aeg-andes-") as temp:
        work = Path(temp)
        report_path, trace_path = work / "report.json", work / "trace.csv"
        name = "GNN.dynamic_benchmark" if pair is None else "GNN.aeg_dynamic_case"
        args = [executable, "-m", name, "--report", str(report_path), "--trace", str(trace_path), "--include-states"]
        if pair is not None:
            raw, dyr = work / "input.raw", work / "input.dyr"
            raw.write_bytes(pair[0])
            dyr.write_bytes(pair[1])
            args.extend(["--raw", str(raw), "--dyr", str(dyr), "--bus", str(bus), "--duration", str(duration)])
        pycode = os.getenv("AEGLAB_ANDES_PYCODE")
        if pycode:
            args.extend(["--pycode-dir", str(Path(pycode).resolve())])
        env = {**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1", "MPLCONFIGDIR": str(work / "matplotlib")}
        try:
            run = subprocess.run(args, cwd=work, env=env, capture_output=True, text=True, timeout=240, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("ANDES could not finish on this host within the four-minute study window.") from exc
        if run.returncode:
            lines = (run.stderr or run.stdout).strip().splitlines()
            detail = lines[-1][:500] if lines else f"exit code {run.returncode}"
            raise ValueError(f"ANDES study failed. {detail}")
        report, data = json.loads(report_path.read_text(encoding="utf-8")), trace_path.read_bytes()
        checked_trace(report, data)
        return report, data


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
    st.dataframe(pd.DataFrame(report["recovery"]), hide_index=True)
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


def _pair(model_set: ModelSet | None = None) -> None:
    st.caption("Positive-sequence stability uses the original RAW/DYR operating point. Supported models are GENROU, GENCLS, EXDC2 and TGOV1, up to 150 buses.")
    if model_set is not None:
        raw_names, dyr_names = model_set.names(".raw"), model_set.names(".dyr")
        if model_set.names(".dll") or model_set.names(".snp"):
            st.info("This set includes a native library or snapshot. Use its matching PSS®E environment to study those dynamics.")
            return
        if len(raw_names) != 1 or len(dyr_names) != 1:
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
    from .aeg_dynamic_case import _check_dynamic_raw, validate_dyr
    from .raw_interchange import _source_records
    _, tables = _source_records(data[0])
    _check_dynamic_raw(tables)
    validate_dyr(data[1], {(int(r[0]), r[1].strip()) for r in tables["generator"]})
    if len(tables["bus"]) > 150:
        raise ValueError("The interactive stability worker accepts up to 150 source buses.")
    st.caption("Matched inputs · " + " + ".join(names))
    recorded = json.loads((RECORDED / "three_bus.json").read_bytes())
    fingerprints = tuple(hashlib.sha256(content).hexdigest() for content in data)
    exact_example = fingerprints == (recorded["case_sha256"], recorded["dyr_sha256"])
    runtime = andes_python()
    if not runtime and not exact_example:
        st.info("The files passed the input checks. Live simulation requires the configured ANDES environment.")
        return
    buses = [int(r[0]) for r in tables["bus"]]
    bus = st.selectbox("Fault bus", buses, index=buses.index(recorded["event"]["bus"]) if exact_example else 0)
    duration = st.number_input("Fault duration (s)", min_value=0.01, max_value=0.5, value=0.1, step=0.01,
                               help="Time between applying and clearing the three-phase fault in this ANDES scenario.")
    identity = (*fingerprints, bus, duration, tuple(names))
    warn_original_study({identity[0]})
    if st.button("Run uploaded dynamic study", disabled=not runtime,
                 help="Start a fresh ANDES simulation using the matched original RAW/DYR and selected fault. A configured ANDES runtime is required."):
        st.session_state.pop("aeg_live_pair", None)
        with st.spinner("Solving the uploaded dynamic study…"):
            report, csv_bytes = live_stability(data, bus=bus, duration=duration)
            report["source_files"] = names
            st.session_state["aeg_live_pair"] = (identity, report, csv_bytes)
    saved = st.session_state.get("aeg_live_pair")
    if saved and saved[0] == identity:
        st.subheader("Live dynamic result")
        _dynamic_result(saved[1], saved[2], "aeg_pair_" + identity[0][:12] + identity[1][:12])
    elif (exact_example and bus == recorded["event"]["bus"] and
          abs(duration - (recorded["event"]["cleared_s"] - recorded["event"]["applied_s"])) < 1e-12):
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
