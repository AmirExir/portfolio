"""AEGLab working case files and field-preserving export of qualified PTI RAW inputs."""
from __future__ import annotations

import base64
import binascii
import gzip
from hashlib import sha256
from io import BytesIO
import json
import re

from .aeg_case import DEMO_CASES, load_demo, load_upload
from .aeg_matpower import MAX_UPLOAD_BYTES
from .aeg_raw import _key
from .aeg_scenario import _read_json, open_scenario, save_scenario
from .aeg_workspace import Workspace
from .raw_interchange import SECTIONS, _check_subset, _fields, _source_records

FORMAT = "aeglab-case-v1"
MAX_CASEFILE_BYTES = (MAX_UPLOAD_BYTES * 4 // 3) + 5 * 1024**2


def save_case(ws: Workspace) -> bytes:
    """Package the original upload or pinned public-library reference and working inputs."""
    case = ws.case
    if case.case_id in DEMO_CASES:
        source = {"demo_id": case.case_id}
    elif case.source_data is not None and case.source_filename is not None:
        source = {"name": case.source_filename, "file_sha256": sha256(case.source_data).hexdigest(),
                  "base64": base64.b64encode(case.source_data).decode("ascii")}
    else:
        raise ValueError("The original file is unavailable. Reopen it to save a working case.")
    scenario = save_scenario(ws)
    if len(scenario) > 4 * 1024**2:
        raise ValueError("The working overlay exceeds the portable format's 4 MiB limit.")
    return json.dumps({"format": FORMAT, "source": source, "scenario": json.loads(scenario)},
                      separators=(",", ":"), allow_nan=False).encode()


def open_case(data: bytes) -> Workspace:
    """Rebuild the original model, check source identity and validate every saved change."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_CASEFILE_BYTES:
        raise ValueError("Select a nonempty AEGLab working case within the file size limit.")
    record = _read_json(data)
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("Unrecognized AEGLab case file.")
    source = record.get("source")
    if not isinstance(source, dict) or not isinstance(record.get("scenario"), dict):
        raise ValueError("Missing source or scenario in the working case.")
    if source.keys() == {"demo_id"} and isinstance(source["demo_id"], str):
        case = load_demo(source["demo_id"])
    elif (source.keys() == {"name", "file_sha256", "base64"} and isinstance(source["name"], str)
          and isinstance(source["base64"], str) and len(source["base64"]) <= 4 * ((MAX_UPLOAD_BYTES + 2) // 3)):
        try:
            payload = base64.b64decode(source["base64"], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("The embedded input is not valid base64.") from exc
        if sha256(payload).hexdigest() != source["file_sha256"]:
            raise ValueError("Embedded source file checksum mismatch.")
        case = load_upload(source["name"], payload)
    else:
        raise ValueError("Invalid source reference in the working case.")
    return open_scenario(case, json.dumps(record["scenario"], separators=(",", ":")).encode())


def supports_raw_export(ws: Workspace) -> bool:
    """Identify PTI source files eligible for preserving and editing original text records."""
    return (ws.case.source_data is not None and
            (ws.case.source_filename or "").lower().endswith((".raw", ".raw.gz")))


# Only fields modeled independently by the RAW importer can be patched.
_RAW_FIELDS = {"bus": {"name": 1}, "load": {"service": 2, "p_mw": 5, "q_mvar": 6}, "fixed shunt": {"service": 2, "p_mw": 3, "q_mvar": 4},
               "generator": {"p_mw": 2, "vm_pu": 6, "max_q_mvar": 4, "min_q_mvar": 5,
                             "max_p_mw": 16, "min_p_mw": 17}, "branch": {"service": 13},
               "transformer": {"service": 11}}
_RAW_KIND = {"branch": "line", "fixed shunt": "shunt"}
_FIELD = re.compile(r"(?:'(?:[^']|'')*'|[^',/\r\n])*")


def _patch_fields(line: str, changes: dict[int, str]) -> str:
    # Read lexical field boundaries. Only replace a changed numeric token. Keep column
    # padding, original delimiters, quotes, comments and line endings byte-for-byte.
    pos = 0
    spans = []
    for i in range(max(changes) + 1):
        match = _FIELD.match(line, pos)
        token = match.group()
        if i in changes:
            begin = pos + len(token) - len(token.lstrip())
            spans.append((begin, pos + len(token.rstrip()), changes[i]))
        pos = match.end()
        if i < max(changes):
            if line[pos:pos + 1] != ",":
                raise ValueError("Could not locate a changed numeric field in its original RAW record.")
            pos += 1
    for start, end, replacement in reversed(spans):
        line = line[:start] + replacement + line[end:]
    return line


def export_raw(ws: Workspace) -> bytes:
    """Copy the RAW with accepted inputs patched. Saved bus solution fields retain source values."""
    if not supports_raw_export(ws):
        raise ValueError("Native RAW export requires an original PTI32/33 RAW file.")
    raw = ws.case.source_data
    if ws.case.source_filename.lower().endswith(".gz"):
        with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
            raw = stream.read(MAX_UPLOAD_BYTES + 1)
    if sha256(raw).hexdigest() != ws.case.source_sha256:
        raise ValueError("Original RAW checksum mismatch.")
    if not ws.parameters and not ws.edits and not ws.names:
        return raw
    remaining = {uid: dict(values) for uid, values in ws.parameters.items()}
    for uid, name in ws.names.items():
        if not uid.startswith("bus:") or len(name) > 12 or not name.isascii() or "'" in name:
            raise ValueError(f"Only bus names of up to 12 ASCII characters without apostrophes can be exported to RAW. Save {uid} in .aegcase.")
        remaining.setdefault(uid, {})["name"] = f"'{name}'"
    for uid, flag in ws.edits.items():
        remaining.setdefault(uid, {})["service"] = int(flag)
    # Decode as UTF-8 without stripping an optional BOM in the unmodified header.
    lines = raw.decode("utf-8").splitlines(keepends=True)
    section = row = 0
    for n in range(3, len(lines)):
        line = lines[n].strip()
        if line == "Q":
            break
        if re.match(r"^0\s+/", line):
            section, row = section + 1, 0
            continue
        kind = SECTIONS[section]
        row += 1
        if kind not in _RAW_FIELDS or (kind == "transformer" and row % 4 != 1):
            continue
        fields = _fields(line)
        if kind == "bus":
            args = [int(fields[0])]
        elif kind in ("branch", "transformer"):
            args = [int(fields[0]), int(fields[1]), fields[2 if kind == "branch" else 3]]
        else:
            args = [int(fields[0]), fields[1]]
        uid = _key(_RAW_KIND.get(kind, kind), *args)
        if uid not in remaining:
            continue
        changes = remaining.pop(uid)
        # Accepted transformers use CZ=1, so the Z row is already on the system MVA base.
        if kind in ("branch", "transformer"):
            z_positions = (3, 4) if kind == "branch" else (0, 1)
            z_fields = {pos: str(changes.pop(key)) for key, pos in zip(("series_r_pu", "series_x_pu"), z_positions)
                        if key in changes}
            if z_fields:
                z_row = n + (kind == "transformer")
                lines[z_row] = _patch_fields(lines[z_row], z_fields)
        if not changes:
            continue
        positions = _RAW_FIELDS[kind]
        if not changes.keys() <= positions.keys():
            raise ValueError(f"Native RAW export does not support these changes on {uid}. Save as .aegcase.")
        if any(value is None for value in changes.values()):
            raise ValueError(f"An unspecified working limit cannot be written as a numeric RAW field for {uid}. Save as .aegcase.")
        if kind == "fixed shunt" and "q_mvar" in changes:
            # RAW BL is injected Mvar at 1 pu, pandapower shunts use consumer sign.
            changes["q_mvar"] = -changes["q_mvar"]
        lines[n] = _patch_fields(lines[n], {positions[key]: str(value) for key, value in changes.items()})
    if remaining:
        raise ValueError(f"Native RAW export cannot represent the working edit to {next(iter(remaining))}. Save as .aegcase.")
    result = "".join(lines).encode("utf-8")
    if len(result) > MAX_UPLOAD_BYTES:
        raise ValueError("The edited RAW exceeds the import size limit.")
    try:
        _, tables = _source_records(result)
        _check_subset(tables)
    except ValueError as exc:
        raise ValueError(f"The edited RAW is outside the supported reimport scope. {exc} Save as .aegcase.") from exc
    return result
