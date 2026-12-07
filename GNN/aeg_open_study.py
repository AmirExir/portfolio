"""Route a selected case and its companion files without mutating the currently open desk."""
from dataclasses import dataclass
from pathlib import Path

from .aeg_case import load_upload
from .aeg_casefile import open_case
from .aeg_model_set import ModelSet, PSCAD_ROLES, PSSE_ROLES, open_model_set, checked_files
from .aeg_modern_ui import open_modern_document
from .aeg_workspace import Workspace

ASPEN = {".olr", ".olx", ".adx", ".adr", ".chf", ".flt"}


@dataclass
class NetlistDocument:
    """User-selected netlist ready for the independent circuit transient solver."""
    filename: str
    source: bytes


def open_study(primary: str, entries: list[tuple[str, bytes]]) -> tuple[object, ModelSet | None]:
    """Construct the complete replacement first and return its document and associated file set."""
    files = checked_files(primary, entries)
    ext = Path(primary).suffix.lower()
    data = files[primary]
    definitions = [name for name in files if name != primary and Path(name).suffix.lower() in {".con", ".csv"}]
    if definitions:
        from .aeg_contingency_file import read_contingencies
        if len(definitions) != 1:
            raise ValueError("Attach one named contingency set to an AC case.")
        name = definitions[0]
        document, group = open_study(primary, [(n, raw) for n, raw in files.items() if n != name])
        if not isinstance(document, Workspace):
            raise ValueError("Contingency definitions require a supported electrical AC case.")
        document.contingency_set = read_contingencies(document.case, name, files[name])
        return document, group
    if ext in ASPEN:
        from .aeg_fault_ui import open_aspen
        return open_aspen(files, primary), None
    if ext in {".cir", ".net"}:
        if len(files) != 1:
            raise ValueError("Open one self-contained RLC netlist.")
        from .aeg_rlc import read_netlist
        read_netlist(data)
        return NetlistDocument(primary, data), None
    group = None
    if ext in PSSE_ROLES | PSCAD_ROLES:
        group = open_model_set(primary, files)
        if ext in PSCAD_ROLES:
            return group.projects.get(primary, group), group
        if ext not in {".raw", ".rawx"}:
            return group, group
    elif len(files) != 1:
        raise ValueError("Attach companion files to their matching PSS®E, PSCAD or ASPEN source.")
    try:
        if ext == ".aegcase":
            return open_case(data), None
        modern = open_modern_document(primary, data)
        if modern is not None:
            return modern, group
        return Workspace(load_upload(primary, data)), group
    except ValueError as exc:
        if group is None or len(files) == 1:
            raise
        group.note = f"AC case import did not qualify. {exc}"
        return group, group
