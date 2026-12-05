"""Read a restricted, literal MATPOWER v2 case without executing MATLAB."""
from __future__ import annotations

import re
from typing import Any

import numpy as np


MAX_UPLOAD_BYTES = 8 * 1024 * 1024
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_ROW = re.compile(rf"{_NUMBER}(?:(?:\s*,\s*|\s+){_NUMBER})*")
_FIELD = re.compile(r"mpc\.(\w+)\s*=\s*")
_SPACE = re.compile(r"\s*")
_CELL = re.compile(r"'((?:[^'\n]|'')*)'")
_META = {"gencost", "areas", "gentype", "genfuel", "bus_name"}
_ELECTRICAL = {"version", "baseMVA", "bus", "branch", "gen"}


def _numeric_table(body: str, key: str) -> np.ndarray:
    records = []
    width = None
    for row in re.split(r"[;\n]", body):
        row = row.strip()
        if not row:
            continue
        if len(row) > 32768 or len(records) >= 50000:
            raise ValueError(f"MATPOWER {key} exceeds supported row length or record count.")
        if not _ROW.fullmatch(row):
            raise ValueError(f"Invalid literal numeric row in MATPOWER {key}.")
        values = np.fromstring(row.replace(",", " "), sep=" ")
        if width is None:
            width = len(values)
        if len(values) != width or not np.isfinite(values).all():
            raise ValueError(f"Ragged or non-finite MATPOWER {key} table.")
        records.append(values)
    if not records:
        raise ValueError(f"Empty MATPOWER {key} table.")
    return np.stack(records)


def _strings(source: str, pos: int, key: str) -> tuple[list[str], int]:
    if source[pos:pos + 1] != "{":
        raise ValueError(f"Expected a literal string array for {key}.")
    result = []
    pos = _SPACE.match(source, pos + 1).end()
    while True:
        close = re.compile(r"\}\s*;").match(source, pos)
        if close:
            return result, close.end()
        entry = _CELL.match(source, pos)
        if entry is None:
            raise ValueError(f"Invalid MATLAB string in {key}.")
        result.append(entry[1].replace("''", "'"))
        pos = re.compile(r"[ \t]*").match(source, entry.end()).end()
        if source[pos:pos + 1] == "}":
            continue
        sep = re.compile(r"(?:[;,]|\r?\n)\s*").match(source, pos)
        if not sep or len(result) > 50000:
            raise ValueError(f"Invalid separator or too many entries in {key}.")
        pos = sep.end()


def _check_inputs(tables: dict[str, Any]) -> None:
    bus, branch, gen = (tables[k] for k in ("bus", "branch", "gen"))
    if bus.shape[1] not in (13, 17) or branch.shape[1] not in (13, 17, 21) or gen.shape[1] not in (10, 21, 25):
        raise ValueError("Expected standard MATPOWER v2 bus, branch and generator columns.")
    if len(bus) > 20000 or len(branch) > 50000 or len(gen) > 50000:
        raise ValueError("Editable import supports up to 20,000 buses, 50,000 branches and 50,000 generators.")
    ids, types = bus[:, 0], bus[:, 1]
    if (not np.array_equal(ids, np.floor(ids)) or np.any((ids < 1) | (ids > 1000000))
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Bus numbers must be unique integers between 1 and 1,000,000.")
    if not np.isin(types, [1, 2, 3, 4]).all() or not np.any(types == 3):
        raise ValueError("Invalid bus type or missing reference bus.")
    if (np.any(bus[:, [7, 9, 11, 12]] <= 0) or np.any(bus[:, 12] > bus[:, 11])
            or not np.isfinite(tables["baseMVA"]) or tables["baseMVA"] <= 0):
        raise ValueError("Invalid base MVA, base kV, initial voltage or bus voltage limits.")
    if not np.isin(branch[:, :2], ids).all() or not np.isin(gen[:, 0], ids).all():
        raise ValueError("Branch or generator references an unknown source bus.")
    if (np.any(branch[:, 0] == branch[:, 1]) or np.any(np.all(branch[:, 2:4] == 0, axis=1))
            or np.any(branch[:, 5:9] < 0) or not np.isin(branch[:, 10], [0, 1]).all()):
        raise ValueError("Invalid branch impedance, terminal, rating, tap or service status.")
    if (not np.isin(gen[:, 7], [0, 1]).all() or np.any(gen[:, 5] <= 0) or np.any(gen[:, 6] <= 0)
            or np.any(gen[:, 4] > gen[:, 3]) or np.any(gen[:, 9] > gen[:, 8])):
        raise ValueError("Invalid generator status, voltage setpoint, machine base or limits.")
    regulating = ids[np.isin(types, [2, 3])]
    regs, counts = np.unique(gen[np.isin(gen[:, 0], regulating), 0], return_counts=True)
    if (not np.array_equal(np.sort(regulating), regs) or np.any(counts != 1)
            or not np.isin(regulating, gen[gen[:, 7] == 1, 0]).all()):
        raise ValueError("Editable MATPOWER imports require one online unit per PV or reference bus.")
    if np.isin(gen[:, 0], ids[types == 4]).any():
        raise ValueError("Generators on type-4 isolated buses require an explicit control model.")
    # pandapower 3.2.1 assigns transformer tap and phase to the HV terminal. The
    # converter also interprets excitation as an inductive shunt. Reject ambiguous rows.
    kv = dict(zip(ids, bus[:, 9], strict=True))
    for row in branch[(~np.isin(branch[:, 8], [0, 1])) | (branch[:, 9] != 0)]:
        if kv[row[0]] < kv[row[1]] or row[4] != 0 or row[3] <= 0:
            raise ValueError("Tap or phase-shifting transformers require a high-side from bus, positive X and zero charging.")


def read_matpower(data: bytes) -> dict[str, Any]:
    """Validate scalar assignments and data tables, rejecting unknown fields or executable syntax."""
    if not 0 < len(data) <= MAX_UPLOAD_BYTES:
        raise ValueError("Supply a non-empty MATPOWER file of at most 8 MiB.")
    source = data.decode("utf-8-sig")
    # Retain percent signs inside quoted names.
    source = re.sub(r"'(?:''|[^'\n])*'|%[^\n]*", lambda m: m[0] if m[0][0] == "'" else "", source)
    header = re.match(r"\s*function\s+mpc\s*=\s*[A-Za-z]\w*(?:\s*\(\s*\))?[ \t]*;?[ \t]*(?:\r?\n|$)", source)
    pos = header.end() if header else 0
    tables: dict[str, Any] = {}
    while pos < len(source):
        pos = _SPACE.match(source, pos).end()
        if pos == len(source) or re.fullmatch(r"end[ \t]*;?\s*", source[pos:]):
            break
        field = _FIELD.match(source, pos)
        if field is None or field[1] not in _ELECTRICAL | _META:
            raise ValueError("Unsupported MATPOWER statement or field. Export a static literal v2 case.")
        key = field[1]
        if key in tables:
            raise ValueError(f"Duplicate MATPOWER assignment for {key}.")
        pos = field.end()
        if key == "version":
            value = re.compile(r"'2'\s*;").match(source, pos)
            if value is None:
                raise ValueError("Editable MATPOWER import requires version '2'.")
            tables[key] = "2"
        elif key == "baseMVA":
            value = re.compile(rf"({_NUMBER})\s*;").match(source, pos)
            if value is None:
                raise ValueError("Expected a literal system base MVA.")
            tables[key] = float(value[1])
        elif key in {"bus_name", "gentype", "genfuel"}:
            tables[key], pos = _strings(source, pos, key)
            continue
        else:
            value = re.compile(r"\[([^\[\]]*)\]\s*;").match(source, pos)
            if value is None:
                raise ValueError(f"Expected a literal numeric table for {key}.")
            tables[key] = _numeric_table(value[1], key)
        pos = value.end()
    if missing := _ELECTRICAL - tables.keys():
        raise ValueError(f"Missing MATPOWER fields: {', '.join(sorted(missing))}.")
    for key, table in (("bus_name", "bus"), ("gentype", "gen"), ("genfuel", "gen")):
        if key in tables and len(tables[key]) != len(tables[table]):
            raise ValueError(f"MATPOWER {key} row count does not match {table}.")
    _check_inputs(tables)
    return tables
