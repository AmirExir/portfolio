"""File menu for session-owned AC cases and PSCAD project documents."""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from .aeg_case import AegCase, DEMO_CASES, MAX_UPLOAD_BYTES, UPLOAD_EXTENSIONS, load_demo, load_upload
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
    st.session_state.aeg_output = [f"Opened {ws.case.name}."]
    st.session_state.aeg_file_revision = st.session_state.get("aeg_file_revision", 0) + 1


def initial_case() -> None:
    """Open the first case or the public study linked from the portfolio."""
    if "aeg_pscad_document" in st.session_state:
        st.session_state.aeg_native_document = st.session_state.pop("aeg_pscad_document")
    if "aeg_workspace" in st.session_state:
        return
    requested = st.query_params.get("case", "ieee24")
    try:
        bus = int(st.query_params.get("bus", ""))
    except ValueError:
        bus = None
    activate_demo(requested if requested in DEMO_CASES else "ieee24", bus if requested in DEMO_CASES else None)
    ws = st.session_state.aeg_workspace
    if len(ws.case.buses) <= 64:
        with st.spinner("Solving the intact public example…"):
            message = ws.execute("run_ac")
        st.session_state.aeg_output.append(message)


def _close_open_dialog() -> None:
    st.session_state.aeg_open_dialog = False


def open_case_button() -> None:
    """Open the same file dialog from the network and native document toolbars."""
    if st.button("Open case", icon=":material/folder_open:", use_container_width=True):
        st.session_state.aeg_open_dialog = True
    if st.session_state.get("aeg_open_dialog"):
        _open_dialog()


@st.dialog("Open case", width="large", on_dismiss=_close_open_dialog)
def _open_dialog() -> None:
    """Keep both upload fields open while selecting and validating a study."""
    from .aeg_open_study import open_study, ASPEN
    from .aeg_model_set import PSSE_ROLES, PSCAD_ROLES, PSCAD_EXTERNAL_ROLES, SET_LIMIT
    suffixes = sorted({*UPLOAD_EXTENSIONS, "aegcase", "cir", "net",
                       *(s[1:] for s in PSSE_ROLES | PSCAD_ROLES), *(s[1:] for s in ASPEN)})
    upload = st.file_uploader("Open a case file", type=suffixes,
                              help="Select the primary case, project or workspace. Use the Mac launcher for private files.")
    companions = st.file_uploader("Companion models and libraries", accept_multiple_files=True,
                                  type=sorted({s[1:] for s in PSSE_ROLES | PSCAD_ROLES | PSCAD_EXTERNAL_ROLES}
                                              | {s[1:] for s in ASPEN}),
                                  help="Select related DYR/DLL, PSCX/PSLX or ordered ASPEN change files alongside their base.")
    st.caption("RAW / RAWX / SAV · PSCAD project or workspace · ASPEN OneLiner · PSLF EPC · MATPOWER · PowerWorld AUX · RLC netlist")
    sample = Path(__file__).with_name("demo") / "psse" / "three_bus.raw"
    st.caption("These example files belong to the same synthetic three-bus system.")
    static, dynamics = st.columns(2)
    static.download_button("Example RAW file", sample.read_bytes(), sample.name, "application/octet-stream")
    dyr_sample = sample.with_suffix(".dyr")
    dynamics.download_button("Example dynamics file", dyr_sample.read_bytes(), dyr_sample.name, "application/octet-stream")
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
    if st.button("Open uploaded case", type="primary", disabled=upload is None):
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
                    st.session_state.aeg_pending_section = "Model files" if group and companions else "One-line & atlas"
                else:
                    if st.session_state.get("aeg_native_document") is None:
                        st.session_state.aeg_background_model_set = st.session_state.get("aeg_model_set")
                    st.session_state.aeg_native_document = document
                    st.session_state.aeg_native_files_open = bool(companions and group and group.family == "PSCAD")
                    for key in ("aeg_pscad_download", "aeg_modern_download", "aeg_native_load_report"):
                        st.session_state.pop(key, None)
                st.session_state.aeg_model_set = group
        except (ValueError, OSError, ImportError) as exc:
            st.error(f"Could not open {upload.name}. {exc}")
        else:
            _close_open_dialog()
            st.rerun()
    st.divider()
    demos = list(DEMO_CASES)
    selected = st.selectbox("Network model", demos, index=demos.index(ws.case.case_id) if ws.case.case_id in demos else 0,
                            format_func=DEMO_CASES.get, key="aeg_library_selection")
    if st.button("Open library case"):
        try:
            activate_demo(selected)
        except (ValueError, OSError, ImportError) as exc:
            st.error(str(exc))
        else:
            st.session_state.aeg_pending_section = "One-line & atlas"
            _close_open_dialog()
            st.rerun()
    with st.expander("Other vendor formats"):
        st.caption("For AC from PSS®E SAV, export a supported RAW. For PSLF binary cases, export EPC. "
                   "Use the vendor workbench to inspect PowerWorld PWB. Open ASPEN OLR or OLX here for fault studies.")
        st.page_link("pages/6_Case_workbench.py", label="Vendor case workbench", icon=":material/open_in_new:")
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
    sig = (ws.case.source_sha256, repr(ws.edits), repr(ws.parameters), repr(ws.limits), kind)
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
