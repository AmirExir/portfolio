"""Build reproducible, connected synthetic replicas of the packaged WECC 179 pair."""
from __future__ import annotations

from hashlib import sha256

from GNN.raw_interchange import SECTIONS, _source_records

RAW_SHA256 = "623ba186fc317abd3e61be456129bebfe8b1512819307e91b659ea7a299baad3"
DYR_SHA256 = "a95918c309bede7abdfe3779b7ecd82471dea13c28f1d5fb245dafb650d4d9e9"
FAULT_BUS = 2
# Original swing's independently solved MW for ANDES's effective line impedances.
# Verified in wecc_reference. Only the extra copies need a specified PV dispatch.
REPLICA_PV_MW = 5174.76120985


def replica_bus(bus: int, copy: int) -> int:
    """Connect replicas at the same unloaded PQ bus and retain the first copy's IDs."""
    return bus if bus == FAULT_BUS else 1000 * copy + bus


def wecc_pair(raw: bytes, dyr: bytes, copies: int) -> tuple[bytes, bytes]:
    """Return the original pair or a test-only derivation with one common fault bus.

    The first swing remains the reference. Other copies use PV at the solved
    swing MW. Equipment, taps and ratings stay per copy.
    Use X_fault / copies to apply the same fault admittance per area.
    """
    if sha256(raw).hexdigest() != RAW_SHA256 or sha256(dyr).hexdigest() != DYR_SHA256:
        raise ValueError("Expected the ANDES 2.0.0 WECC 179 RAW and GENCLS DYR.")
    if copies not in range(1, 13):
        raise ValueError("Choose 1 to 12 WECC replicas.")
    if copies == 1:
        return raw, dyr
    _, tables = _source_records(raw)
    lines = [raw.decode("ascii").splitlines()[0], f"SYNTHETIC TEST: {copies} WECC replicas",
             f"Shared bus 2, replica swings converted to PV at {REPLICA_PV_MW} MW"]
    # The hash pins the columns and ensures no loads, shunts or machines at bus 2.
    for section in SECTIONS:
        for copy in range(1 if section in {"zone", "owner"} else copies):
            for i, source in enumerate(tables[section]):
                row = source.copy()
                if section == "transformer" and i % 4:
                    lines.append(",".join(row))
                    continue
                if section == "bus":
                    if copy and int(row[0]) == FAULT_BUS:
                        continue
                    if copy and row[3] == "3":
                        row[3] = "2"
                if copy and section == "generator" and row[0] == "76":
                    row[2] = str(REPLICA_PV_MW)
                for col in range(2 if section in {"branch", "transformer"} else 1):
                    row[col] = str(replica_bus(int(row[col]), copy))
                quoted = {"branch": (2,), "transformer": (3, 10)}.get(section, (1,))
                for col in quoted:
                    row[col] = f"'{row[col]}'"
                lines.append(",".join(row))
        lines.append(f"0 / End of {section} data")
    models = []
    for copy in range(copies):
        for record in dyr.decode("ascii").splitlines():
            bus, data = record.split(maxsplit=1)
            models.append(f"{replica_bus(int(bus), copy)} {data}")
    return ("\n".join([*lines, "Q", ""])).encode("ascii"), ("\n".join(models) + "\n").encode("ascii")
