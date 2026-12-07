"""Classical initial symmetrical bus faults for explicitly parameterized ASPEN v15 OLX networks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import atan2, degrees, isclose, isfinite, sqrt
from pathlib import Path
from uuid import UUID
from xml.etree import ElementTree as ET

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .aspen_case import AspenCase, _CaseTree, _check_terminal, _fields, _guid, _tables, inspect_olx


@dataclass(frozen=True)
class FaultSpec:
    """Fault R and X in ohms on the selected phase or common ground path."""
    bus_id: str
    connection: str = "3PH"
    r_ohm: float = 0.
    x_ohm: float = 0.
    prefault_pu: float = 1.
    outage_branch_id: str | None = None

    def validate(self) -> None:
        """Check independent electrical inputs before assembling a matrix."""
        if self.connection not in ("3PH", "LL-BC", "1LG-A", "2LG-BC"):
            raise ValueError("Unsupported classical fault connection.")
        if not all(isfinite(x) for x in (self.prefault_pu, self.r_ohm, self.x_ohm)):
            raise ValueError("Supply finite fault impedance and voltage.")
        if self.prefault_pu <= 0 or self.r_ohm < 0:
            raise ValueError("Prefault voltage must be positive and fault resistance must be nonnegative.")


def _value(fields: dict, key: str) -> float:
    if key not in fields or fields[key] == "":
        raise ValueError(f"The portable fault engine requires an explicit {key} field.")
    value = float(fields[key])
    if not isfinite(value):
        raise ValueError(f"Nonfinite {key} in the fault network.")
    return value


def _in_service(fields: dict, key: str) -> bool:
    flag = _value(fields, key)
    if flag not in (1, 2):
        raise ValueError(f"Unsupported {key} service flag {flag:g}.")
    return flag == 1


def _admittance(z: complex, key: str) -> complex:
    if not z or z.real < 0:
        raise ValueError(f"Unsupported zero series impedance or negative resistance on {key}.")
    return 1 / z


def _network(case: AspenCase, root: ET.Element, sequences: tuple[int, ...], outage: str | None) -> tuple[dict, list, list]:
    tables = _tables(root)
    other = sorted(k for k, table in tables.items() if len(table) and k not in {"BUS", "LINE", "GEN", "GENUNIT", "AREA", "ZONE", "OWNER"})
    if other:
        raise ValueError("The portable fault engine covers lines and synchronous generator units. "
                         "This file also contains " + ", ".join(other) + ". Use the native OneLiner engine.")
    buses = {UUID(row["bus_id"]): row for row in case.buses.to_dict("records")}
    excluded = _guid(outage) if outage is not None else None
    if excluded is not None and not any(
        UUID(row.branch_id) == excluded and row.kind == "LINE" and row.status == "In service"
        for row in case.branches.itertuples()
    ):
        raise ValueError("Select one in-service OLX line GUID for the pre-fault outage.")
    lines = []
    for record in tables.get("LINE", []):
        f = _fields(record, "LINE")
        if not _in_service(f, "LN_FLAG") or (excluded is not None and _guid(f["OBJGUID"]) == excluded):
            continue
        a, b = (UUID(_check_terminal(f, end, buses)) for end in (1, 2))
        if a == b or not isclose(buses[a]["nominal_kv"], buses[b]["nominal_kv"], rel_tol=1e-8):
            raise ValueError("Portable line model requires distinct terminals at the same nominal kV.")
        model = {}
        for seq in sequences:
            suffix = "0" if seq == 0 else ""
            z = complex(_value(f, "LN_R" + suffix), _value(f, "LN_X" + suffix))
            shunts = [complex(_value(f, "LN_G" + end + suffix), _value(f, "LN_B" + end + suffix))
                      for end in ("1", "2")]
            model[seq] = (_admittance(z, f["OBJGUID"]), *shunts)
        lines.append((a, b, model))
    groups = {}
    unit_ids = set()
    obj_ids = set(buses) | {UUID(uid) for uid in case.branches.branch_id}
    for record in tables.get("GEN", []):
        f = _fields(record, "GEN")
        guid = _guid(f["OBJGUID"])
        if guid in obj_ids or ("GN_GUID" in f and _guid(f["GN_GUID"]) != guid):
            raise ValueError("Conflicting or duplicate generator-group GUID.")
        obj_ids.add(guid)
        online = _in_service(f, "GN_FLAG")
        if online and any(_value(f, key) != 0 for key in ("GN_ILIMIT1", "GN_ILIMIT2")):
            raise ValueError("Use native OneLiner for a current-limited generator group.")
        groups[guid] = (UUID(_check_terminal(f, 1, buses)), online)
    sources = []
    for record in tables.get("GENUNIT", []):
        f = _fields(record, "GENUNIT")
        bus = UUID(_check_terminal(f, 1, buses))
        uid, parent = _guid(f["OBJGUID"]), _guid(f["PGUID1"])
        if (uid in obj_ids or ("GU_GUID" in f and _guid(f["GU_GUID"]) != uid)
                or parent not in groups or groups[parent][0] != bus):
            raise ValueError("Generator unit lacks an unambiguous parent, GUID or matching terminal.")
        obj_ids.add(uid)
        sid = f.get("SID") or f.get("GU_CID")
        if not sid or ("GU_CID" in f and f["GU_CID"] != sid) or (parent, sid) in unit_ids:
            raise ValueError("Generator unit ID is missing or ambiguous.")
        unit_ids.add((parent, sid))
        if not _in_service(f, "GU_FLAG") or not groups[parent][1]:
            continue
        rated = _value(f, "GU_MVARATE")
        if rated <= 0:
            raise ValueError("Expected a positive generator-unit MVA base.")
        model = {}
        for seq in sequences:
            suffix = "" if seq == 1 else str(seq)
            z = complex(_value(f, "GU_R" + suffix), _value(f, "GU_X" + suffix)) * case.base_mva / rated
            if seq == 0:
                # GU_RG and GU_XG are physical neutral impedance in ohms, on the actual bus.
                neutral = complex(_value(f, "GU_RG"), _value(f, "GU_XG"))
                if neutral.real < 0:
                    raise ValueError("Unsupported negative generator neutral resistance.")
                z += 3 * neutral * case.base_mva / buses[bus]["nominal_kv"]**2
            model[seq] = _admittance(z, str(uid))
        sources.append((bus, model))
    return buses, lines, sources


def _thevenin(bus: UUID, member: set, lines: list, sources: list, sequence: int) -> complex:
    index = {uid: i for i, uid in enumerate(sorted(member))}
    row, col, values = [], [], []
    for a, b, model in lines:
        if a in index:
            y, sh_a, sh_b = model[sequence]
            i, j = index[a], index[b]
            row.extend((i, i, j, j))
            col.extend((i, j, i, j))
            values.extend((y + sh_a, -y, -y, y + sh_b))
    for uid, model in sources:
        if uid in index:
            row.append(index[uid])
            col.append(index[uid])
            values.append(model[sequence])
    size = len(index)
    matrix = coo_matrix((values, (row, col)), shape=(size, size), dtype=complex).tocsc()
    inj = np.zeros(size, dtype=complex)
    inj[index[bus]] = 1
    try:
        voltage = splu(matrix).solve(inj)
    except RuntimeError as exc:
        raise ValueError(f"Singular sequence-{sequence} network at the fault location.") from exc
    if not np.isfinite(voltage).all() or np.max(np.abs(matrix @ voltage - inj)) > 1e-7:
        raise ValueError(f"Sequence-{sequence} network residual exceeds 1e-7 pu.")
    return complex(voltage[index[bus]])


def solve_olx_fault(data: bytes, spec: FaultSpec) -> dict:
    """Calculate RMS phase fault currents from source impedances and an explicit prefault voltage."""
    spec.validate()
    case = inspect_olx(data)
    root = ET.fromstring(data, parser=ET.XMLParser(target=_CaseTree()))
    sequences = {"3PH": (1,), "LL-BC": (1, 2), "1LG-A": (1, 2, 0), "2LG-BC": (1, 2, 0)}[spec.connection]
    try:
        buses, lines, sources = _network(case, root, sequences, spec.outage_branch_id)
    except KeyError as exc:
        raise ValueError(f"The OLX fault input lacks a required source field {exc}.") from exc
    uid = _guid(spec.bus_id)
    if uid not in buses:
        raise ValueError("The selected fault bus is absent from the source.")
    neighbors = {u: set() for u in buses}
    for a, b, *_ in lines:
        neighbors[a].add(b)
        neighbors[b].add(a)
    island, stack = {uid}, [uid]
    while stack:
        adjacent = neighbors[stack.pop()] - island
        stack.extend(adjacent)
        island.update(adjacent)
    if not any(s[0] in island for s in sources):
        raise ValueError("The selected bus has no in-service synchronous source in its connected island.")
    kv = buses[uid]["nominal_kv"]
    zb = kv * kv / case.base_mva
    ib_ka = case.base_mva / (sqrt(3.) * kv)
    if not all(isfinite(value) and value > 0 for value in (zb, ib_ka)):
        raise ValueError("Inconsistent system MVA and bus kV bases.")
    z = {seq: _thevenin(uid, island, lines, sources, seq) for seq in sequences}
    zf = complex(spec.r_ohm, spec.x_ohm) / zb
    v = spec.prefault_pu
    # Sequence networks at the fault port; all returned currents are RMS primary kA.
    def quotient(numerator: complex, denominator: complex) -> complex:
        if abs(denominator) < 1e-12:
            raise ValueError("Singular sequence-network connection at the fault point.")
        return numerator / denominator

    if spec.connection == "3PH":
        i = quotient(v, z[1] + zf) * ib_ka
        a = complex(-.5, sqrt(3) / 2)
        currents = (i, a.conjugate() * i, a * i)
    elif spec.connection == "LL-BC":
        ib = -1j * sqrt(3) * quotient(v, z[1] + z[2] + zf) * ib_ka
        currents = (0j, ib, -ib)
    elif spec.connection == "1LG-A":
        currents = (3 * quotient(v, z[1] + z[2] + z[0] + 3*zf) * ib_ka, 0j, 0j)
    else:
        # B and C meet at a common point connected to ground through one Zf.
        ground_path = z[0] + 3*zf
        parallel = quotient(z[2] * ground_path, z[2] + ground_path)
        i1 = quotient(v, z[1] + parallel) * ib_ka
        i2 = -i1 * quotient(ground_path, z[2] + ground_path)
        i0 = -i1 - i2
        a = complex(-.5, sqrt(3) / 2)
        currents = (0j, i0 + a.conjugate()*i1 + a*i2, i0 + a*i1 + a.conjugate()*i2)
    if not all(isfinite(abs(i)) for i in currents):
        raise ValueError("The supplied voltage and impedances produce nonfinite phase currents.")
    return {"engine": "AEGLab classical symmetrical components · SciPy sparse LU", "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": case.source_sha256, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "base_mva": case.base_mva, "bus_guid": spec.bus_id, "bus_number": buses[uid]["bus_number"],
            "bus_name": buses[uid]["name"], "bus_kv": kv, "fault": spec.connection, "r_ohm": spec.r_ohm, "x_ohm": spec.x_ohm,
            "prefault_positive_sequence_pu": spec.prefault_pu, "prefault_angle_deg": 0., "island_buses": len(island),
            "prefault_outage_line_guid": spec.outage_branch_id,
            "source_units_in_island": sum(s[0] in island for s in sources),
            "z1_r_pu": z[1].real, "z1_x_pu": z[1].imag,
            "z2_r_pu": z[2].real if 2 in z else None, "z2_x_pu": z[2].imag if 2 in z else None,
            "z0_r_pu": z[0].real if 0 in z else None, "z0_x_pu": z[0].imag if 0 in z else None,
            "phase_currents": [{"phase": p, "rms_ka": abs(i), "angle_deg": degrees(atan2(i.imag, i.real)) if abs(i) else None}
                               for p, i in zip("ABC", currents, strict=True)],
            "assumptions": ["Classical initial symmetrical RMS. Source subtransient impedance on each machine MVA base.",
                            "Balanced prefault positive-sequence voltage at the fault bus is set by the study input. "
                            "The phase-A reference angle is zero degrees. No prestudy load flow or voltage correction factor.",
                            "Lines retain both terminal shunts. The same line impedances apply in positive and negative sequence.",
                            "Three-phase impedance is per phase. Line-to-line impedance is between B and C. Ground faults use one shared impedance to ground."]}
