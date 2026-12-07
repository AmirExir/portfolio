"""Read independent bolted bus faults from the documented OneLiner v15 text layout."""
from __future__ import annotations

import re
import shlex

from .aspen_case import AspenCase
from .aspen_fault import FaultSpec


def read_flt(data: bytes, case: AspenCase) -> tuple[tuple[str, FaultSpec], ...]:
    """Match each independent, single-record FLT event to a unique OLX bus name and base kV."""
    if not 0 < len(data) <= 64 * 1024:
        raise ValueError("Choose a nonempty event FLT up to 64 KiB.")
    lines = data.decode("utf-8-sig").strip().splitlines()
    if not lines or not re.fullmatch(r"\[ASPEN SIMULTANEOUS FAULT SPECIFICATION VERSION 15(?:\.\d+)*\]",
                                     lines[0].strip(), flags=re.I):
        raise ValueError("Expected the ASPEN v15 simultaneous fault specification header.")
    events: list[tuple[str, FaultSpec]] = []
    names = set()
    blocks = re.split(r"\n\s*\n", "\n".join(lines[1:]).strip())
    if len(blocks) > 100:
        raise ValueError("Choose a file with at most 100 independent FLT events.")
    for block in blocks:
        # A blank line separates independent studies; adjacent noncontinued records are simultaneous.
        logical = re.sub(r"[ \t]+/[ \t]*\n", " ", block).strip()
        if len(logical.splitlines()) != 1:
            raise ValueError("Select FLT studies with one bus fault per event. Simultaneous actions require OneLiner.")
        fields = shlex.split(logical)
        if len(fields) != 15 or fields[3] != "0":
            raise ValueError("Only a single source-bus FLT record is supported. Use OneLiner for branch or multi-terminal events.")
        name = fields[0]
        if not name or name in names or len(name) > 127:
            raise ValueError("Each FLT event needs a unique, nonempty description of up to 127 characters.")
        connection = {("0", "0"): "3PH", ("0", "1"): "1LG-A", ("1", "2"): "2LG-BC",
                      ("1", "3"): "LL-BC"}.get(tuple(fields[1:3]))
        if not connection or any(float(value) != 0. for value in fields[4:13]):
            raise ValueError("This FLT reader accepts bolted ABC, A–G, BC–G or B–C bus faults with zero impedance fields.")
        bus_name, kv = fields[13].strip().casefold(), float(fields[14])
        matches = case.buses.loc[case.buses.name.str.strip().str.casefold().eq(bus_name) & case.buses.nominal_kv.eq(kv)]
        if len(matches) != 1:
            raise ValueError(f"FLT bus {fields[13]!r} at {kv:g} kV does not match exactly one source bus.")
        names.add(name)
        events.append((name, FaultSpec(str(matches.iloc[0].bus_id), connection)))
    return tuple(events)
