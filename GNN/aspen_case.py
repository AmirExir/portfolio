"""Inspect a GUID-identified ASPEN v15 OLX export without executing a study."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import atan2, degrees, hypot, isclose, isfinite
import re
from uuid import UUID
from xml.etree import ElementTree as ET

import pandas as pd


MAX_BYTES = 32 * 1024 * 1024
BRANCH_PREFIX = {"LINE": "LN", "XFMR": "FX", "SHIFTER": "PS", "SWITCH": "SW"}
BRANCH_COLUMNS = ["branch_id", "from_bus", "to_bus", "circuit_id", "kind", "status", "rating_a", "rating_mva"]


@dataclass(frozen=True)
class AspenCase:
    """Topology and inventory from one source export, without simulated or predicted results."""

    version: str
    source_sha256: str
    base_mva: float
    buses: pd.DataFrame
    branches: pd.DataFrame
    inventory: dict[str, int]

    @property
    def inventory_only(self) -> dict[str, int]:
        """Count records outside the bus and two-terminal display contract."""
        return {k: v for k, v in self.inventory.items() if k != "BUS" and k not in BRANCH_PREFIX and v}


class _CaseTree(ET.TreeBuilder):
    """Read ordinary case XML with bounded structural complexity and no DTD processing."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = self.nodes = 0

    def start(self, tag: str, attrs: dict[str, str]) -> ET.Element:
        self.depth += 1
        self.nodes += 1
        if self.depth > 40 or self.nodes > 400_000:
            raise ValueError("OLX exceeds the supported XML nesting or element count.")
        return super().start(tag, attrs)

    def end(self, tag: str) -> ET.Element:
        self.depth -= 1
        return super().end(tag)

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("OLX DTD declarations are unsupported.")


def _number(value: str, label: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"Non-finite OLX {label}.")
    return number


def _guid(value: str) -> UUID:
    try:
        result = UUID(value)
    except ValueError as exc:
        raise ValueError("A source object or terminal lacks a valid OLX GUID.") from exc
    if result.int == 0:
        raise ValueError("OLX contains an unassigned GUID.")
    return result


def _fields(record: ET.Element, kind: str) -> dict[str, str]:
    placement = list(record.iter("OLNET"))
    if len(placement) != 1 or placement[0].get("OBJTYPE") != kind:
        raise ValueError(f"Expected one OLNET placement record of type {kind}.")
    fields = {}
    for tag in ("OLNETFIELD", "DATAFIELD"):
        elements = placement[0].iter(tag) if tag == "OLNETFIELD" else record.iter(tag)
        for field in elements:
            key = field.get("NAME", "")
            if not key or field.get("VALUE") is None:
                raise ValueError(f"Malformed {kind} field in OLX.")
            # Some records contain repeated user-defined fields. They are outside the topology model.
            if key.endswith("_UDFS"):
                continue
            if key in fields:
                raise ValueError(f"Ambiguous {kind}.{key} field.")
            fields[key] = field.attrib["VALUE"].strip()
    return fields


def _tables(root: ET.Element) -> dict[str, ET.Element]:
    tables = {}
    for table in root.iter("OLXDBTABLE"):
        kind = table.get("NAME", "")
        if not kind or kind in tables or len(table) != int(table.get("RECCOUNT", "-1")):
            raise ValueError("Ambiguous OLX table name or inconsistent record count.")
        tables[kind] = table
    counts = root.findall("OBJCOUNT")
    if len(counts) != 1 or int(counts[0].get("COUNT", "-1")) != sum(map(len, tables.values())):
        raise ValueError("The OLX object total disagrees with its tables.")
    declared = {key: int(n) for key, n in counts[0].attrib.items() if key != "COUNT" and int(n) != 0}
    actual = {key: len(table) for key, table in tables.items() if len(table)}
    if actual != declared or not actual.get("BUS"):
        raise ValueError("Missing BUS table or incomplete OLX equipment inventory.")
    return tables


def _bus(fields: dict[str, str]) -> dict:
    guid = fields.get("OBJGUID") or fields.get("BS_GUID", "")
    _guid(guid)
    name = fields.get("BS_NAME") or fields.get("TERMNAME1", "")
    kv = _number(fields.get("BS_KV") or fields.get("TERMKV1", ""), "nominal voltage")
    number = fields.get("BS_NO") or fields.get("TERMBNO1", "")
    number = int(number) if number else None
    if not name or kv <= 0 or number is not None and not 0 <= number <= 999999:
        raise ValueError("Invalid source bus name, nominal voltage or bus number.")
    voltage = angle = None
    if fields.get("BS_VR") and fields.get("BS_VI"):
        real = _number(fields["BS_VR"], "stored voltage real component")
        imag = _number(fields["BS_VI"], "stored voltage imaginary component")
        voltage = hypot(real, imag)
        angle = degrees(atan2(imag, real)) if voltage else None
    return dict(bus_id=guid, bus_number=number, name=name, nominal_kv=kv,
                stored_voltage_pu=voltage, stored_angle_deg=angle)


def _check_terminal(fields: dict[str, str], end: int, buses: dict[UUID, dict]) -> str:
    """Resolve a terminal by original GUID and check other supplied identity fields against it."""
    key = _guid(fields.get(f"TERMGUID{end}", ""))
    if key not in buses:
        raise ValueError("An OLX terminal refers to a bus outside the supplied BUS table.")
    bus = buses[key]
    name, kv, num = (fields.get(prefix + str(end)) for prefix in ("TERMNAME", "TERMKV", "TERMBNO"))
    if ((name and name.casefold() != bus["name"].casefold()) or
            (kv and not isclose(_number(kv, "terminal kV"), bus["nominal_kv"], rel_tol=1e-6)) or
            (num and bus["bus_number"] is not None and int(num) != bus["bus_number"])):
        raise ValueError("OLX terminal identities disagree with the referenced source bus.")
    return bus["bus_id"]


def _branch(kind: str, fields: dict[str, str], buses: dict[UUID, dict]) -> dict:
    prefix = BRANCH_PREFIX[kind]
    guid = fields.get("OBJGUID") or fields.get(prefix + "_GUID", "")
    _guid(guid)
    circuit = fields.get("CKTID", fields.get(prefix + "_CID"))
    if circuit is None:
        raise ValueError(f"{kind} lacks its source circuit identifier.")
    state = fields.get(prefix + "_FLAG", "")
    status = {"": "Unknown", "1": "In service", "2": "Out of service"}.get(state)
    if status is None:
        raise ValueError(f"Invalid {kind} in-service flag.")
    if kind == "SWITCH" and state == "1":
        status = {"7": "Closed", "0": "Open", "": "Unknown"}.get(fields.get("SW_STAT", ""))
        if status is None:
            raise ValueError("Invalid OLX switch position.")
    ampere = fields.get({"LINE": "LN_RATG1", "SWITCH": "SW_RATING"}.get(kind, ""))
    mva = fields.get(prefix + "_MVA1") if kind in {"XFMR", "SHIFTER"} else None
    ampere = _number(ampere, "ampere rating") if ampere else None
    mva = _number(mva, "MVA rating") if mva else None
    if any(r is not None and r < 0 for r in (ampere, mva)):
        raise ValueError("Negative OLX equipment rating.")
    start, end = (_check_terminal(fields, terminal, buses) for terminal in (1, 2))
    return dict(branch_id=guid, from_bus=start, to_bus=end, circuit_id=circuit, kind=kind,
                status=status, rating_a=ampere, rating_mva=mva)


def inspect_olx(data: bytes) -> AspenCase:
    """Read source buses, supported two-terminal devices and all record counts in a full v15 OLX file."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Provide a nonempty OLX XML file of at most 32 MiB.")
    try:
        root = ET.fromstring(data, parser=ET.XMLParser(target=_CaseTree()))
    except (ET.ParseError, LookupError) as exc:
        raise ValueError("Expected a complete ASPEN OLX XML export.") from exc
    if root.tag != "ASPENOLXDB":
        raise ValueError("Expected ASPENOLXDB. ADX changes and native OLR binaries require a full OLX export.")
    version = root.get("OLRVERSION", "")
    if not re.fullmatch(r"15(?:\.\d+)+", version):
        raise ValueError("Only documented ASPEN v15 OLX tables are supported.")
    params = root.findall("SYSTEMPARAMS")
    if len(params) != 1:
        raise ValueError("Expected one OLX SYSTEMPARAMS section.")
    base = _number(params[0].get("baseMVA", ""), "system base MVA")
    if base <= 0:
        raise ValueError("OLX system MVA base must be positive.")
    tables = _tables(root)
    buses = {}
    numbered = set()
    for record in tables["BUS"]:
        fields = _fields(record, "BUS")
        row = _bus(fields)
        guid = _guid(row["bus_id"])
        number = row["bus_number"]
        if guid in buses or (number and number in numbered):
            raise ValueError("Duplicate bus GUID or nonzero source bus number.")
        buses[guid] = row
        numbered.add(number)
        # Reconcile identity duplicates when both record data and network placement carry them.
        if fields.get("BS_GUID") and guid != _guid(fields["BS_GUID"]):
            raise ValueError("Conflicting bus GUID fields.")
        if fields.get("TERMGUID1"):
            if _check_terminal(fields, 1, buses) != row["bus_id"]:
                raise ValueError("Conflicting bus placement GUID.")
    branches = []
    equipment_ids = set(buses)
    for kind in BRANCH_PREFIX:
        for record in tables.get(kind, ()):
            fields = _fields(record, kind)
            item = _branch(kind, fields, buses)
            guid = _guid(item["branch_id"])
            if guid in equipment_ids:
                raise ValueError("Duplicate source equipment GUID.")
            for key, expected, convert in ((BRANCH_PREFIX[kind] + "_GUID", guid, _guid),
                                           (BRANCH_PREFIX[kind] + "_CID", item["circuit_id"], str)):
                if key in fields and convert(fields[key]) != expected:
                    raise ValueError(f"Conflicting source {kind} identifier.")
            equipment_ids.add(guid)
            branches.append(item)
    bus_frame = pd.DataFrame(list(buses.values())).astype({"bus_number": "Int64"})
    return AspenCase(version, hashlib.sha256(data).hexdigest(), base, bus_frame,
                     pd.DataFrame(branches, columns=BRANCH_COLUMNS), {key: len(t) for key, t in tables.items()})
