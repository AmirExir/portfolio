"""Native PL/QL edits on inspected PSS®E RAW 34/35 and RAWX 35 source records."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
import gzip
from io import BytesIO
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import re
from typing import Any

from .aeg_casefile import _patch_fields
from .aeg_matpower import MAX_UPLOAD_BYTES
from .raw_interchange import _fields

Load = tuple[int, str]
_FIELD = {"p_mw": "pl", "q_mvar": "ql"}
_GAP = re.compile(r"[ \t\r\n]*")
_JSON = json.JSONDecoder()


def _validated(changes: Mapping[Load, Mapping[str, float]]) -> dict[Load, dict[str, float]]:
    if not isinstance(changes, Mapping):
        raise ValueError("Select a load by its source bus and load ID.")
    out = {}
    for uid, values in changes.items():
        if (not isinstance(uid, tuple) or len(uid) != 2 or type(uid[0]) is not int or
                not isinstance(uid[1], str) or not isinstance(values, Mapping) or not values or
                not values.keys() <= _FIELD.keys()):
            raise ValueError("Only constant-power PL in MW and QL in Mvar may be edited, using the original load ID.")
        try:
            if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in values.values()):
                raise ValueError("Load setpoints must be finite numbers.")
            out[uid] = {k: float(v) for k, v in values.items()}
        except OverflowError as exc:
            raise ValueError("Load setpoint exceeds the supported numeric range.") from exc
    return out


def _raw(source: bytes, changes: dict) -> bytes:
    lines = source.decode("utf-8").splitlines(keepends=True)
    in_load = finished = False
    matched = set()
    for i in range(3, len(lines)):
        line = lines[i].strip()
        if re.match(r"^0\s*(?:,\s*)?/", line):
            if in_load:
                if not re.search(r"\bEND\s+OF\s+LOAD\s+DATA\b", line, re.I):
                    raise ValueError("Cannot identify the original RAW load-section end.")
                finished = True
                break
            in_load = bool(re.search(r"\bBEGIN\s+LOAD\s+DATA\b", line, re.I))
        elif in_load and line and not line.startswith(("@!", "/")):
            row = _fields(line)
            uid = (int(row[0]), row[1].strip())
            if uid in changes:
                if uid in matched:
                    raise ValueError("Duplicate RAW load identity.")
                matched.add(uid)
                fields = {5 if key == "p_mw" else 6: repr(value) for key, value in changes[uid].items()}
                if any(not isfinite(float(row[j])) for j in fields):
                    raise ValueError("A changed PL/QL field lacks an explicit finite source value.")
                lines[i] = _patch_fields(lines[i], fields)
    if not finished or matched != changes.keys():
        raise ValueError("Cannot map every edit to a unique, explicitly delimited RAW load record.")
    return "".join(lines).encode("utf-8")


def _items(text: str, pos: int, *, obj: bool) -> Iterator[tuple[str | None, Any, int, int]]:
    """Walk one JSON object/array without normalizing source syntax or reserializing other fields."""
    if text[pos] != ("{" if obj else "["):
        raise ValueError("Invalid RAWX table structure.")
    pos = _GAP.match(text, pos + 1).end()
    stop = "}" if obj else "]"
    while text[pos] != stop:
        name = None
        if obj:
            name, end = _JSON.raw_decode(text, pos)
            pos = _GAP.match(text, end).end()
            if not isinstance(name, str) or text[pos] != ":":
                raise ValueError("Invalid RAWX table field.")
            pos = _GAP.match(text, pos + 1).end()
        value, end = _JSON.raw_decode(text, pos)
        yield name, value, pos, end
        pos = _GAP.match(text, end).end()
        if text[pos] != stop:
            if text[pos] != ",":
                raise ValueError("Invalid RAWX table separator.")
            pos = _GAP.match(text, pos + 1).end()


def _members(text: str, pos: int) -> dict[str, int]:
    result = {}
    for name, _, start, _end in _items(text, pos, obj=True):
        key = name.casefold()
        if key in result:
            raise ValueError("Duplicate RAWX object field.")
        result[key] = start
    return result


def _rawx(source: bytes, changes: dict) -> bytes:
    encoding = "utf-8-sig" if source.startswith(b"\xef\xbb\xbf") else "utf-8"
    text = source.decode(encoding)
    network = _members(text, _GAP.match(text).end())["network"]
    table = _members(text, network)
    load = _members(text, table["load"])
    field_names, _ = _JSON.raw_decode(text, load["fields"])
    fields = [name.casefold() for name in field_names]
    if len(fields) != len(set(fields)) or not {"ibus", "loadid", "pl", "ql"} <= set(fields):
        raise ValueError("RAWX load records require unique IBUS, LOADID, PL and QL columns.")
    bus, device = fields.index("ibus"), fields.index("loadid")
    matched, patches = set(), []
    for _, row, begin, _ in _items(text, load["data"], obj=False):
        if not isinstance(row, list) or len(row) != len(fields) or type(row[bus]) is not int or not isinstance(row[device], str):
            raise ValueError("Invalid RAWX load identity or record width.")
        uid = (row[bus], row[device].strip())
        if uid in changes:
            if uid in matched:
                raise ValueError("Duplicate RAWX load identity.")
            matched.add(uid)
            columns = {fields.index(_FIELD[key]): value for key, value in changes[uid].items()}
            for i, (_, old, start, end) in enumerate(_items(text, begin, obj=False)):
                if i in columns:
                    if type(old) not in (int, float) or not isfinite(old):
                        raise ValueError("A changed PL/QL field lacks an explicit finite source value.")
                    patches.append((start, end, repr(columns[i])))
    if matched != changes.keys():
        raise ValueError("Cannot map every edit to a unique RAWX load.")
    parts, last = [], 0
    for start, end, token in patches:
        parts.extend([text[last:start], token])
        last = end
    return ("".join(parts) + text[last:]).encode(encoding)


def export_modern_loads(filename: str, source: bytes, changes: Mapping[Load, Mapping[str, float]]) -> bytes:
    """Return a derived modern case with exact native load PL/QL edits and freshly verified records."""
    from .aeg_psse_inventory import inspect_modern_case

    updates = _validated(changes)
    if not isinstance(source, bytes) or not 0 < len(source) <= MAX_UPLOAD_BYTES:
        raise ValueError("Choose a nonempty source up to 8 MiB.")
    name = Path(filename).name
    compressed = name.lower().endswith(".gz")
    raw = source
    if compressed:
        name = Path(name).stem
        try:
            with gzip.GzipFile(fileobj=BytesIO(source)) as stream:
                raw = stream.read(MAX_UPLOAD_BYTES + 1)
        except (OSError, EOFError) as exc:
            raise ValueError("Invalid compressed PSS®E source.") from exc
    if not 0 < len(raw) <= MAX_UPLOAD_BYTES:
        raise ValueError("The expanded source exceeds the case-size limit.")
    original = inspect_modern_case(name, raw)
    loads = {(row["bus_id"], row["load_id"]): row for row in original["loads"]}
    if not updates.keys() <= loads.keys():
        raise ValueError("A changed load ID is absent from the original modern case.")
    updates = {uid: changed for uid, values in updates.items()
               if (changed := {k: v for k, v in values.items() if v != loads[uid][k]})}
    if not updates:
        return source
    try:
        native = _rawx(raw, updates) if name.lower().endswith(".rawx") else _raw(raw, updates)
    except (IndexError, KeyError, TypeError, UnicodeError, RecursionError) as exc:
        raise ValueError("Unsupported modern PSS®E load record layout.") from exc
    reopened = inspect_modern_case(name, native)
    expected = []
    for row in original["loads"]:
        expected.append({**row, **updates.get((row["bus_id"], row["load_id"]), {})})
    if reopened["loads"] != expected or original["buses"] != reopened["buses"] or original["branches"] != reopened["branches"]:
        raise ValueError("Modern file failed independent reinspection of its loads, buses or circuits.")
    output = gzip.compress(native, mtime=0) if compressed else native
    if len(output) > MAX_UPLOAD_BYTES:
        raise ValueError("Edited file exceeds the case-size limit.")
    return output
