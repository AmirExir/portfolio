"""File menu for session-owned AC cases and PSCAD project documents."""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from .aeg_case import AegCase, DEMO_CASES, MAX_UPLOAD_BYTES, UPLOAD_EXTENSIONS, load_demo
from .aeg_casefile import MAX_CASEFILE_BYTES, save_case, export_raw, supports_raw_export
from .aeg_workspace import Workspace


@st.cache_resource(show_spinner=False, max_entries=6)
def public_case(case_id: str) -> AegCase:
    """Share immutable public source models between sessions."""
    return load_demo(case_id)


def activate_demo(case_id: str, bus: int | None = None) -> None:
    """Start a fresh working copy and apply an explicit deep-linked bus selection."""
    ws = Workspace(public_case(case_id))
    if bus is not None and bus in set(ws.case.buses.bus_id):
        ws.execute("focus_bus", bus_id=bus)
        ws.execute("grow")
        ws.view_history.clear()
    activate_workspace(ws)


def activate_workspace(ws: Workspace) -> None:
    """Install a validated source atomically and clear outputs of the previous file."""
    st.session_state.aeg_workspace = ws
    st.session_state.pop("aeg_native_document", None)
    st.session_state.pop("aeg_background_model_set", None)
    st.session_state.pop("aeg_model_set", None)
    st.session_state.pop("aeg_native_files_open", None)
    st.session_state.pop("aeg_prepared_case", None)
    for key in ("result", "snapshot", "sensitivity", "gnn", "timeline", "candidate", "candidate_snapshot"):
        st.session_state.pop(f"aeg_interconnection_{key}", None)
    st.session_state.aeg_output = [f"Opened {ws.case.name}."]
    st.session_state.aeg_file_revision = st.session_state.get("aeg_file_revision", 0) + 1


def initial_case() -> None:
    """Open the first case or the public study linked from the portfolio."""
    if "aeg_pscad_document" in st.session_state:
        st.session_state.aeg_native_document = st.session_state.pop("aeg_pscad_document")
    if "aeg_workspace" in st.session_state:
        return
    requested = st.query_params.get("case", "mv_oberrhein")
    try:
        bus = int(st.query_params.get("bus", ""))
    except ValueError:
        bus = None
    activate_demo(requested if requested in DEMO_CASES else "mv_oberrhein", bus if requested in DEMO_CASES else None)
    ws = st.session_state.aeg_workspace
    if "case" not in st.query_params and bus is None:
        ws.execute("grow")
        ws.execute("grow")
        ws.view_history.clear()
    if len(ws.case.buses) <= 64 or ws.case.case_id == "mv_oberrhein":
        with st.spinner("Solving the intact public example…"):
            message = ws.execute("run_ac")
        st.session_state.aeg_output.append(message)


def _close_open_dialog() -> None:
    st.session_state.aeg_open_dialog = False
    st.session_state.pop("aeg_open_purpose", None)


def request_study_files(section: str) -> None:
    """Request the toolbar's file dialog for a particular analysis on the next app rerun."""
    st.session_state.aeg_open_purpose = section
    st.session_state.aeg_open_dialog = True
    st.session_state.pop("aeg_open_scope", None)


def open_case_button(study: str | None = None) -> None:
    """Open the same file dialog from the network and native document toolbars."""
    label = "Open study files" if study else "Open case"
    if st.button(label, icon=":material/folder_open:", use_container_width=True,
                 help="Open a network case for AC power flow, or choose All supported files for other studies."
                 if study else "Open a supported case, project or native file set. Choose a public example or upload a working copy."):
        st.session_state.aeg_open_purpose = study
        st.session_state.pop("aeg_open_scope", None)
        st.session_state.aeg_open_dialog = True
    if st.session_state.get("aeg_open_dialog"):
        _open_dialog()


@st.dialog("Open case", width="large", on_dismiss=_close_open_dialog)
def _open_dialog() -> None:
    """Keep both upload fields open while selecting and validating a study."""
    from .aeg_open_study import open_study, ASPEN
    from .aeg_model_set import PSSE_ROLES, PSCAD_ROLES, PSCAD_EXTERNAL_ROLES, SET_LIMIT
    purpose = st.session_state.get("aeg_open_purpose")
    if purpose == "Steady state":
        scope = st.radio("File selection", ["Steady-state cases", "All supported files"], horizontal=True,
                         key="aeg_open_scope", help="Choose All supported files to open PSS®E dynamics, PSCAD or ASPEN documents.")
        if scope == "All supported files":
            purpose = None
    case_types = {"Steady state": {*UPLOAD_EXTENSIONS, "aegcase", "sav", "rawx"},
                  "Interconnection": {*UPLOAD_EXTENSIONS, "aegcase"},
                  "Contingencies": {*UPLOAD_EXTENSIONS, "aegcase"}, "Dynamics": {"raw", "rawx", "sav", "dyr"},
                  "Short circuit": {"olx", "olr"}, "EMT": {"cir", "net", "pscx", "pslx", "pswx", "inf", "out", "psout"}}
    companions_by_study = {"Contingencies": {"csv", "con"}, "Interconnection": {"csv", "con"},
                           "Dynamics": {s[1:] for s in PSSE_ROLES},
                           "Short circuit": {"adx", "adr", "chf", "flt"}, "EMT": {s[1:] for s in PSCAD_ROLES | PSCAD_EXTERNAL_ROLES}}
    suffixes = case_types.get(purpose, {*UPLOAD_EXTENSIONS, "aegcase", "cir", "net",
                                       *(s[1:] for s in PSSE_ROLES | PSCAD_ROLES), *(s[1:] for s in ASPEN)})
    companion_types = companions_by_study.get(purpose, {"con", "csv", *(s[1:] for s in PSSE_ROLES | PSCAD_ROLES | PSCAD_EXTERNAL_ROLES),
                                                         *(s[1:] for s in ASPEN)})
    if purpose:
        st.markdown(f"**{purpose} study files**")
    upload = st.file_uploader("Open a case file", type=sorted(suffixes),
                              help="Select the primary case, project or workspace. Use the Mac launcher for private files.")
    companions = []
    if purpose == "Steady state":
        st.caption("A single supported PSS®E RAW, PSLF EPC, PowerWorld AUX or MATPOWER case supplies the AC model. "
                   "SAV, RAWX and newer RAW revisions have separate inventory workflows. "
                   "Use Contingencies for outage definitions or Dynamics for a matching DYR.")
    else:
        companions = st.file_uploader("Companion models and libraries", accept_multiple_files=True,
                                      type=sorted(companion_types),
                                      help="Select matching outage definitions, dynamic models, project libraries or ordered ASPEN changes.")
    if purpose == "Contingencies":
        st.caption("Open a supported AC case. Optionally attach a named single-outage CON or a CSV with contingency,equipment_id columns.")
    elif purpose == "Interconnection":
        st.caption("Open a supported AC case and optional single-outage definitions. Load the hourly demand profile in the Interconnection view.")
    elif purpose == "Dynamics":
        st.caption("Choose a base RAW and matching DYR. Attach one numeric IDV or psspy event excerpt for fault timing. Native PSS®E libraries are identified with their case.")
    elif purpose == "EMT":
        st.caption("Open a circuit netlist, PSCAD project with its dependencies, or an INF with matching OUT channel blocks.")
    elif purpose == "Short circuit":
        st.caption("Open a full OLX with an optional v15 single-bus FLT, or a native OLR with ordered ADX/CHF changes.")
    elif purpose is None:
        st.caption("PSS®E RAW / RAWX / SAV · PSCAD project or workspace · ASPEN OneLiner · PSLF EPC · MATPOWER · PowerWorld AUX · RLC netlist")
    sample = Path(__file__).with_name("demo") / "psse" / "three_bus.raw"
    if purpose in (None, "Steady state", "Dynamics", "Contingencies"):
        with st.expander("Example files"):
            static, companion = st.columns(2)
            static.download_button("Example RAW file", sample.read_bytes(), sample.name, "application/octet-stream")
            if purpose == "Contingencies":
                companion.download_button("Example outage file", "CONTINGENCY 'West to East A'\nOPEN BRANCH FROM BUS 101 TO BUS 205 CKT A\nEND\n",
                                          "three_bus.con", "text/plain")
            elif purpose != "Steady state":
                dyr_sample = sample.with_suffix(".dyr")
                companion.download_button("Example dynamics file", dyr_sample.read_bytes(), dyr_sample.name, "application/octet-stream")
                if purpose == "Dynamics":
                    event, python_event = st.columns(2)
                    event.download_button("Example fault IDV", sample.with_suffix(".idv").read_bytes(), "three_bus.idv", "text/plain")
                    python_event.download_button("Example psspy event file", sample.with_name("three_bus_event.py.txt").read_bytes(),
                                                 "three_bus_event.py", "text/plain")
    ws = st.session_state.aeg_workspace
    doc = st.session_state.get("aeg_native_document")
    attached = st.session_state.get("aeg_model_set")
    if ws.change_count:
        st.warning(f"{ws.case.name} has {ws.change_count} unsaved network "
                   f"{'change' if ws.change_count == 1 else 'changes'}. "
                   "Opening another network or library case replaces these edits. Save As keeps a copy.")
    document_edits = max(len(getattr(doc, "edits", {})), len(getattr(attached, "edits", {})))
    if document_edits:
        st.warning(f"Opening another case replaces {document_edits} unsaved document "
                   f"{'change' if document_edits == 1 else 'changes'}. Save As keeps a copy.")
    if st.button("Open uploaded case", type="primary", disabled=upload is None,
                 help="Validate the selected inputs and open their working document in this AEGLab session."):
        try:
            ext = Path(upload.name).suffix.lower()
            if ext == ".aegcase":
                limit = MAX_CASEFILE_BYTES
            else:
                limit = SET_LIMIT if ext in ASPEN | {".dll", ".snp", ".sav", ".psout", ".out"} else MAX_UPLOAD_BYTES
            if not 0 < upload.size <= limit:
                raise ValueError(f"Choose a nonempty primary file no larger than {limit / 1024**2:.1f} MiB.")
            if len(companions) > 31 or upload.size + sum(f.size for f in companions) > SET_LIMIT:
                raise ValueError("Select up to 32 files and 32 MiB in total.")
            with st.spinner("Reading case and validating source records…"):
                entries = [(f.name, f.getvalue()) for f in [upload, *companions]]
                document, group = open_study(upload.name, entries)
                if isinstance(document, Workspace):
                    activate_workspace(document)
                    if purpose == "Interconnection":
                        st.session_state.aeg_pending_section = purpose
                    elif document.contingency_set or purpose == "Contingencies":
                        st.session_state.aeg_pending_section = "Contingencies"
                    elif purpose and purpose != "Steady state":
                        st.session_state.aeg_pending_section = purpose
                    else:
                        st.session_state.aeg_pending_section = "Model files" if group and companions else "One-line & atlas"
                else:
                    if purpose in {"Contingencies", "Interconnection"}:
                        raise ValueError("This source has no qualified AC conversion for the selected study.")
                    if st.session_state.get("aeg_native_document") is None:
                        st.session_state.aeg_background_model_set = st.session_state.get("aeg_model_set")
                    st.session_state.aeg_native_document = document
                    st.session_state.aeg_native_files_open = ("emt" if purpose == "EMT" and group and upload.name in group.projects
                                                             else bool(companions and group and group.family == "PSCAD"))
                    for key in ("aeg_pscad_download", "aeg_modern_download", "aeg_native_load_report"):
                        st.session_state.pop(key, None)
                st.session_state.aeg_model_set = group
        except (ValueError, OSError, ImportError) as exc:
            st.error(f"Could not open {upload.name}. {exc}")
        else:
            _close_open_dialog()
            st.rerun()
    show_library = purpose in {None, "Steady state", "Contingencies", "Interconnection"}
    if show_library:
        st.divider()
        demos = list(DEMO_CASES)
        selected = st.selectbox("Network model", demos, index=demos.index(ws.case.case_id) if ws.case.case_id in demos else 0,
                                format_func=DEMO_CASES.get, key="aeg_library_selection")
    if show_library and st.button("Open library case"):
        try:
            activate_demo(selected)
        except (ValueError, OSError, ImportError) as exc:
            st.error(str(exc))
        else:
            st.session_state.aeg_pending_section = purpose if purpose in {"Contingencies", "Interconnection"} else "One-line & atlas"
            _close_open_dialog()
            st.rerun()
    with st.expander("Other vendor formats"):
        st.caption("For AC from PSS®E SAV, export a supported RAW. For PSLF binary cases, export EPC. "
                   "Use the vendor workbench to inspect PowerWorld PWB. Open ASPEN OLR or OLX here for fault studies.")
        if st.button("Vendor case workbench", icon=":material/folder_copy:"):
            if doc is None:
                st.session_state.aeg_pending_section = "Vendor cases"
            else:
                st.session_state.aeg_native_files_open = "vendor"
            _close_open_dialog()
            st.rerun()
    if st.button("Cancel", key="aeg_cancel_open"):
        _close_open_dialog()
        st.rerun()


def save_menu(ws: Workspace) -> None:
    """Offer a portable working file and the applicable native export."""
    from .aeg_scenario import save_scenario
    st.caption(f"{ws.case.name} · {ws.change_count} working changes")
    options = ["AEGLab working case", "Scenario overlay"]
    if supports_raw_export(ws):
        options.insert(0, "PSS®E RAW")
    from .aeg_epc_export import export_epc, supports_epc_export
    if supports_epc_export(ws):
        options.insert(0, "PSLF EPC")
    kind = st.radio("File format", options, key="aeg_save_format_" + ws.case.source_sha256)
    if kind == "AEGLab working case":
        st.caption("Reopens the source case, equipment edits and study criteria together.")
    elif kind == "PSS®E RAW":
        st.caption("Write supported edits to a new RAW. Study results and screening limits belong in the study report.")
    elif kind == "PSLF EPC":
        st.caption("Write a solved copy for a supported column layout with eligible setpoint edits and unchanged service states.")
    else:
        st.caption("A compact JSON edit set for reopening against the identical source.")
    sig = (ws.case.source_sha256, repr(ws.edits), repr(ws.parameters), repr(ws.names), repr(ws.limits), kind)
    if st.button("Prepare file"):
        try:
            if kind == "PSS®E RAW":
                data, ext = export_raw(ws), ".raw"
            elif kind == "PSLF EPC":
                with st.spinner("Solving and verifying the EPC copy…"):
                    data, ext = export_epc(ws), ".epc"
            elif kind == "AEGLab working case":
                data, ext = save_case(ws), ".aegcase"
            else:
                data, ext = save_scenario(ws), ".json"
            st.session_state.aeg_prepared_case = (sig, data, ext)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    ready = st.session_state.get("aeg_prepared_case")
    if ready and ready[0] == sig:
        st.download_button("Download working copy", ready[1], file_name=Path(ws.case.name).stem + "-working" + ready[2],
                           mime="application/octet-stream")
