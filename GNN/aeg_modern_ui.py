"""Open, inspect and save load setpoints in a modern PSS/E exchange document."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from gzip import GzipFile
from io import BytesIO
from hashlib import sha256

from .aeg_matpower import MAX_UPLOAD_BYTES
import streamlit as st


@dataclass
class ModernDocument:
    """Session-local source inventory and constant-power edits indexed by original load identity."""
    report: dict
    source: bytes
    edits: dict[tuple[int, str], dict[str, float]] = field(default_factory=dict)

    @property
    def filename(self) -> str:
        """Original file name."""
        return self.report["filename"]


def open_modern_document(filename: str, data: bytes) -> ModernDocument | None:
    """Identify supported modern formats, including bounded gzip, before the legacy solve path."""
    from .aeg_psse_inventory import modern_revision, inspect_modern_case

    path = Path(filename)
    name = path.stem if path.suffix.lower() == ".gz" else path.name
    if Path(name).suffix.lower() not in {".raw", ".rawx"}:
        return None
    raw = data
    if path.suffix.lower() == ".gz":
        try:
            with GzipFile(fileobj=BytesIO(data)) as stream:
                raw = stream.read(MAX_UPLOAD_BYTES + 1)
        except (OSError, EOFError) as exc:
            raise ValueError("Invalid compressed PSS®E case.") from exc
    if modern_revision(name, raw) is None:
        return None
    report = inspect_modern_case(name, raw)
    report.update(filename=path.name, source_file_sha256=sha256(data).hexdigest())
    return ModernDocument(report, data)


def save_modern_menu(doc: ModernDocument) -> None:
    """Offer a verified copy in the original RAW or RAWX format."""
    from .aeg_modern_loads import export_modern_loads

    path = Path(doc.filename)
    suffix = path.suffix
    if suffix.lower() == ".gz":
        suffix = Path(path.stem).suffix + suffix
    filename = path.name[:-len(suffix)] + "-working" + suffix
    revision = (doc.report["source_file_sha256"], repr(doc.edits))
    st.caption("Copies the source case with the selected constant-power load edits. Saved source voltages and flows retain their original values.")
    if st.button("Prepare native file"):
        try:
            data = export_modern_loads(doc.filename, doc.source, doc.edits)
            st.session_state.aeg_modern_download = (revision, data)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    ready = st.session_state.get("aeg_modern_download")
    if ready and ready[0] == revision:
        st.download_button("Download working copy", ready[1], file_name=filename,
                           mime="application/octet-stream")


def edit_modern_loads(doc: ModernDocument) -> None:
    """Edit explicitly stored PL and QL values on one identified load."""
    loads = {(r["bus_id"], r["load_id"]): r for r in doc.report["loads"]}
    if not loads:
        st.info("This file contains no load records.")
        return
    key = st.selectbox("Load", list(loads), format_func=lambda k: f"Bus {k[0]} · load {k[1]}",
                       key=f"modern_load_{doc.report['sha256']}")
    source = loads[key]
    values = {f: doc.edits.get(key, {}).get(f, source[f]) for f in ("p_mw", "q_mvar")}
    inputs = {}
    with st.form(f"modern_setpoints_{doc.report['sha256']}_{key}_{values}"):
        cols = st.columns(2)
        for col, (name, value), label in zip(cols, values.items(), ["Constant P (MW)", "Constant Q (Mvar)"], strict=True):
            if value is not None:
                inputs[name] = col.number_input(label, value=float(value), format="%.6f")
            else:
                col.caption(f"{label} is unspecified in this source record.")
        if st.form_submit_button("Apply load setpoints", disabled=not inputs):
            changed = {name: val for name, val in inputs.items() if val != source[name]}
            if changed:
                doc.edits[key] = changed
            else:
                doc.edits.pop(key, None)
            st.rerun()
    st.caption("PL and QL are the constant-power portions of this load. Current and admittance portions retain their source values.")
