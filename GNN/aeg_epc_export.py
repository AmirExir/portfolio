"""Field-preserving Save As for the validated, solved PSLF EPC text profile."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import BytesIO
from math import isclose
import re

from .aeg_case import load_upload
from .aeg_epc import SNAPSHOT_NOTE, _has_snapshot_note
from .aeg_matpower import MAX_UPLOAD_BYTES
from .aeg_studies import solve_case
from .aeg_workspace import Workspace

_HEADING = re.compile(r"^\s*([a-z][a-z 0-9_-]*?)\s+data\s*\[\s*\d+\s*\](.*)", re.I)
_TOKEN = re.compile(r'"[^"]*"|[^\s]+')
# Qualify column ordering independently from the permissive PowerIO reader. Only
# these three sections are touched. All continuation records remain verbatim.
_EXPECTED = {"bus": ("ty", "vsched", "volt", "angle"),
             "generator": ("st", "---no--", "reg_name", "prf", "qrf", "ar", "zone", "pgen", "pmax", "pmin", "qgen"),
             "load": ("st", "mw", "mvar", "mw_i", "mvar_i", "mw_z", "mvar_z")}


def supports_epc_export(ws: Workspace) -> bool:
    """Recognize editable EPC sources which can be checked for native text export."""
    return ws.case.source_data is not None and (ws.case.source_filename or "").lower().endswith((".epc", ".epc.gz"))


@dataclass(frozen=True)
class _Row:
    number: int
    section: str
    bus: int
    uid: str
    fields: list[re.Match]

    def update(self, line: str, changes: dict[int, float]) -> str:
        for index, value in sorted(changes.items(), reverse=True):
            field = self.fields[index]
            if not isclose(float(field.group()), value, rel_tol=0, abs_tol=1e-12):
                line = line[:field.start()] + format(value, ".14g") + line[field.end():]
        return line


_GEN_BOUNDS = {"max_p_mw": 9, "min_p_mw": 10, "max_q_mvar": 12, "min_q_mvar": 13}


def _rows(lines: list[str], require_gen_bounds: bool = False) -> Iterator[_Row]:
    section = ""
    for number, line in enumerate(lines):
        header = _HEADING.match(line)
        if header:
            section = header[1].lower().strip()
            if section in _EXPECTED:
                names = header[2].lower().split()
                start = _EXPECTED[section][0]
                expected = _EXPECTED[section]
                if require_gen_bounds and section == "generator":
                    expected += ("qmax", "qmin")
                if start not in names or tuple(names[names.index(start):][:len(expected)]) != expected:
                    raise ValueError(f"Unqualified {section} EPC column layout. Save as .aegcase.")
            continue
        if section not in _EXPECTED or not re.match(r"^\s*\d+\s+", line):
            continue
        boundary = re.search(r'\s+:\s+', line)
        if boundary is None:
            continue
        key = [m.group().strip('"').strip() for m in _TOKEN.finditer(line, 0, boundary.start())]
        bus = int(key[0])
        uid = f"bus:{bus}" if section == "bus" else f"{section}:{bus}:{key[3]}"
        yield _Row(number, section, bus, uid, list(_TOKEN.finditer(line, boundary.end())))


def export_epc(ws: Workspace) -> bytes:
    """Write an edited EPC snapshot and reimport it to check the saved operating point.

    The current EPC profile requires intact equipment and one supplied island. MW/Mvar
    inputs and local voltage targets are eligible. Bus states and online unit outputs
    are refreshed from a full, converged AC base solve. Source format and IDs are kept.
    """
    if not supports_epc_export(ws):
        raise ValueError("Native EPC export requires the original editable PSLF EPC text.")
    case = ws.case
    raw = case.source_data
    if case.source_filename.lower().endswith(".gz"):
        with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
            raw = stream.read(MAX_UPLOAD_BYTES + 1)
    if sha256(raw).hexdigest() != case.source_sha256:
        raise ValueError("Original EPC checksum mismatch.")
    if ws.edits:
        raise ValueError("EPC export qualifies fixed service states. Save switching changes as .aegcase.")
    if ws.names:
        raise ValueError("Working equipment names are preserved in .aegcase. Save as .aegcase.")
    check_bounds = False
    for uid, fields in ws.parameters.items():
        if fields.keys() & _GEN_BOUNDS.keys():
            check_bounds = True
        if None in fields.values() or not fields.keys() <= {"p_mw", "q_mvar", "vm_pu", *_GEN_BOUNDS}:
            raise ValueError(f"EPC export does not support this working property on {uid}. Save as .aegcase.")
    if not ws.parameters:
        return raw
    report = solve_case(case, parameters=ws.parameters, limits=ws.limits, include_injections=True)
    if report["status"] != "converged":
        raise ValueError("EPC export requires a converged AC base with all buses supplied. Save as .aegcase.")
    buses = {row["bus_id"]: row for row in report["buses"]}
    injections = report["generator_injections"]
    current = ws.working_equipment().set_index("equipment_id")
    units = current[current.pp_table.isin(["ext_grid", "gen"])]
    if units.groupby("bus_id").vm_pu.nunique().gt(1).any():
        raise ValueError("The EPC bus has multiple voltage schedules. Save as .aegcase.")
    regulated = dict(zip(units.bus_id, units.vm_pu, strict=True))
    lines = raw.decode("latin1").splitlines(keepends=True)
    if not _has_snapshot_note(raw):
        index = next((i for i, line in enumerate(lines) if line.strip().lower() == "comments"), None)
        if index is None:
            raise ValueError("The EPC lacks a comments section for its fixed-control snapshot declaration.")
        ending = lines[index][len(lines[index].rstrip("\r\n")):]
        lines.insert(index + 1, SNAPSHOT_NOTE + ending)
    edited = set()
    for row in _rows(lines, check_bounds):
        values = ws.parameters.get(row.uid, {})
        updates = {}
        if row.section == "bus":
            updates = {2: buses[row.bus]["vm_pu"], 3: buses[row.bus]["angle_degree"]}
            if row.bus in regulated:
                updates[1] = regulated[row.bus]
        elif row.section == "generator":
            actual = injections.get(row.uid, {})
            updates = {index: actual[key] for index, key in [(8, "p_mw"), (11, "q_mvar")] if key in actual}
            for key, index in {"p_mw": 8, "q_mvar": 11, **_GEN_BOUNDS}.items():
                if key in values:
                    updates[index] = values[key]
        else:
            updates = {index: values[key] for index, key in [(1, "p_mw"), (2, "q_mvar")] if key in values}
        if values:
            edited.add(row.uid)
        lines[row.number] = row.update(lines[row.number], updates)
    if edited != ws.parameters.keys():
        raise ValueError("Unable to map every edit to a source EPC record. Save as .aegcase.")
    result = "".join(lines).encode("latin1")
    # Reopen using exactly the same PowerIO-to-pandapower path as a user opening
    # this download; it independently solves and checks every saved bus state.
    reopened = Workspace(load_upload("working.epc", result))
    if not case.equipment.equipment_id.equals(reopened.case.equipment.equipment_id):
        raise ValueError("EPC export failed the source equipment identity check.")
    # Check independent inputs on *all* devices, including generators whose
    # regulated voltages diverged from target when Q limits bound in the new state.
    for uid in current.index[current.pp_table.isin(["load", "gen", "sgen", "ext_grid"])]:
        expected = ws.editable_values(uid)
        restored = reopened.editable_values(uid)
        if restored.keys() != expected.keys() or any(
                not isclose(restored[key], value, rel_tol=1e-12, abs_tol=1e-8) for key, value in expected.items()):
            raise ValueError(f"{uid} lost a working setpoint in the solved EPC. Save as .aegcase.")
    return result
