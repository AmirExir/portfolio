"""File menu for session-owned AC cases and PSCAD project documents."""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from .aeg_case import AegCase, DEMO_CASES, MAX_UPLOAD_BYTES, UPLOAD_EXTENSIONS, load_demo, load_upload
from .aeg_casefile import MAX_CASEFILE_BYTES, open_case, save_case, export_raw, supports_raw_export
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
    st.session_state.pop("aeg_prepared_case", None)
    st.session_state.aeg_output = [f"Opened {ws.case.name}."]
    st.session_state.aeg_file_revision = st.session_state.get("aeg_file_revision", 0) + 1


def initial_case() -> None:
    """Open the first case or the public study linked from the portfolio."""
    if "aeg_pscad_document" in st.session_state:
        st.session_state.aeg_native_document = st.session_state.pop("aeg_pscad_document")
    if "aeg_workspace" in st.session_state:
        return
    requested = st.query_params.get("case", "ieee14")
    try:
        bus = int(st.query_params.get("bus", ""))
    except ValueError:
        bus = None
    activate_demo(requested if requested in DEMO_CASES else "ieee14", bus if requested in DEMO_CASES else None)


def open_menu() -> None:
    """Expose file upload first and retain the active document after a failed open."""
    upload = st.file_uploader("Open a case file", type=[*UPLOAD_EXTENSIONS, "aegcase", "rawx", "pscx", "pslx"],
                              help="Case and project inputs accept up to 8 MiB. Uploads are processed on this server. Use the Mac launcher for private cases.")
    st.caption("PSS®E RAW v32–35 / RAWX v35 · PSLF EPC · MATPOWER M · qualified PowerWorld AUX · PSCAD PSCX / PSLX · AEGLab case")
    sample = Path(__file__).with_name("demo") / "psse" / "three_bus.raw"
    st.download_button("Example RAW file", sample.read_bytes(), "three_bus.raw", "application/octet-stream")
    ws = st.session_state.aeg_workspace
    doc = st.session_state.get("aeg_native_document")
    dirty = len(doc.edits) if doc is not None else ws.change_count
    if dirty:
        st.warning(f"Opening another file replaces {dirty} working changes. Save As keeps a copy.")
    if st.button("Open uploaded case", type="primary", disabled=upload is None):
        try:
            ext = Path(upload.name).suffix.lower()
            limit = MAX_CASEFILE_BYTES if ext == ".aegcase" else MAX_UPLOAD_BYTES
            if not 0 < upload.size <= limit:
                raise ValueError(f"Choose a nonempty file no larger than {limit / 1024**2:.1f} MiB.")
            data = upload.getvalue()
            with st.spinner("Reading case and validating source records…"):
                if ext in {".pscx", ".pslx"}:
                    from .aeg_pscad_file import open_project
                    st.session_state.aeg_native_document = open_project(upload.name, data)
                    st.session_state.pop("aeg_pscad_download", None)
                else:
                    from .aeg_modern_ui import open_modern_document
                    modern = open_modern_document(upload.name, data)
                    if modern is not None:
                        st.session_state.aeg_native_document = modern
                        st.session_state.pop("aeg_modern_download", None)
                    else:
                        loaded = open_case(data) if ext == ".aegcase" else Workspace(load_upload(upload.name, data))
                        activate_workspace(loaded)
                        st.session_state.aeg_pending_section = "One-line & atlas"
        except (ValueError, OSError, ImportError) as exc:
            st.error(f"Could not open {upload.name}. {exc}")
        else:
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
            st.rerun()
    with st.expander("Other vendor formats"):
        st.caption("For PSS®E SAV, export a supported RAW from PSS®E. For PSLF binary cases, export EPC. "
                   "Use the vendor workbench for PowerWorld PWB and ASPEN exchange files.")
        st.page_link("pages/6_Case_workbench.py", label="Vendor case workbench", icon=":material/open_in_new:")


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
