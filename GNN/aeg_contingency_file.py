"""Read named independent N−1 outages against the exact electrical inventory of a case."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

from .aeg_case import AegCase


@dataclass(frozen=True)
class ContingencySet:
    """Validated file identity and ordered pairs of source contingency name and equipment ID."""
    filename: str
    sha256: str
    case_sha256: str
    definitions: tuple[tuple[str, str], ...]


def _csv_records(source: str) -> list[tuple[str, str]]:
    reader = csv.reader(StringIO(source, newline=""), strict=True)
    if next(reader, None) != ["contingency", "equipment_id"]:
        raise ValueError("Use a CSV with the two columns contingency,equipment_id in that order.")
    records = []
    for row in reader:
        if not row:
            continue
        if len(row) != 2:
            raise ValueError(f"Expected two fields on CSV line {reader.line_num}.")
        records.append((row[0].strip(), row[1].strip()))
    return records


def _con_records(case: AegCase, source: str) -> list[tuple[str, str]]:
    branches = case.branches
    if "circuit_id" not in branches:
        raise ValueError("This case has no original circuit IDs for CON matching. Use its equipment IDs in CSV.")
    circuits: dict[tuple[int, int, str], list[str]] = {}
    for row in branches.itertuples():
        terminals = sorted((int(row.from_bus), int(row.to_bus)))
        key = (*terminals, str(row.circuit_id).strip())
        circuits.setdefault(key, []).append(str(row.branch_id))
    records = []
    name = equipment = None
    finished = False
    title = re.compile(r"""CONTINGENCY\s+(?:'([^']+)'|"([^"]+)"|(\S+))""", re.I)
    action = re.compile(r"""OPEN\s+BRANCH\s+FROM\s+BUS\s+(\d+)\s+TO\s+BUS\s+(\d+)\s+CKT\s+(?:'([^']+)'|"([^"]+)"|(\S+))""", re.I)
    for line_no, line in enumerate(source.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith(("/", "@!", "!")):
            continue
        if finished:
            raise ValueError(f"Unexpected statement following final END on CON line {line_no}.")
        if line.upper() == "END":
            if name is None:
                finished = True
            elif equipment is None:
                raise ValueError(f"Contingency {name} has no supported outage.")
            else:
                records.append((name, equipment))
                name = equipment = None
            continue
        start = title.fullmatch(line)
        if name is None and start:
            name = next(group.strip() for group in start.groups() if group is not None)
            continue
        opened = action.fullmatch(line)
        if name is not None and equipment is None and opened:
            circuit = next(group.strip() for group in opened.groups()[2:] if group is not None)
            terminals = sorted((int(opened[1]), int(opened[2])))
            matches = circuits.get((*terminals, circuit), [])
            if len(matches) != 1:
                raise ValueError(f"CON line {line_no} resolves to {len(matches)} circuits for {terminals[0]}–{terminals[1]} CKT {circuit}.")
            equipment = matches[0]
            continue
        raise ValueError(f"Unsupported CON statement on line {line_no}. Each named N−1 must contain one OPEN BRANCH action.")
    if name is not None:
        raise ValueError(f"Missing END for contingency {name}.")
    return records


def read_contingencies(case: AegCase, filename: str, data: bytes) -> ContingencySet:
    """Reject unknown or ambiguous IDs, repeated actions/names and partial event definitions."""
    if not 0 < len(data) <= 1024**2:
        raise ValueError("Select a nonempty UTF-8 contingency file of up to 1 MiB.")
    try:
        source = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the contingency definitions as UTF-8.") from exc
    suffix = Path(filename).suffix.lower()
    if suffix == ".con":
        records = _con_records(case, source)
    elif suffix == ".csv":
        try:
            records = _csv_records(source)
        except csv.Error as exc:
            raise ValueError(f"Invalid contingency CSV. {exc}") from exc
    else:
        raise ValueError("Select a CON or CSV contingency definition file.")
    if not records:
        raise ValueError("The file contains no named outages.")
    valid = set(case.equipment.equipment_id)
    names, ids = set(), set()
    for name, uid in records:
        if not name or len(name) > 160 or any(ord(c) < 32 for c in name):
            raise ValueError("Use a nonempty contingency name of up to 160 printable characters.")
        if name.casefold() in names or uid in ids:
            raise ValueError(f"Duplicate contingency name or equipment ID at {name} / {uid}. Select distinct single outages.")
        if uid not in valid:
            raise ValueError(f"The source case has no equipment ID {uid!r}.")
        names.add(name.casefold())
        ids.add(uid)
    return ContingencySet(filename, sha256(data).hexdigest(), case.source_sha256, tuple(records))
