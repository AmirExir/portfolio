"""Replay a compatible positive-sequence RAW export with ANDES and retain source bus identities."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .output_files import new_output


# These are the ordered data sections of the v32/v33 reader in ANDES 2.0.0.
SECTIONS = ("bus", "load", "fixed shunt", "generator", "branch", "transformer", "area",
            "two-terminal DC", "VSC DC", "impedance correction", "multi-terminal DC",
            "multi-section line", "zone", "inter-area transfer", "owner", "FACTS", "switched shunt", "GNE")
AC_SECTIONS = {"bus", "load", "fixed shunt", "generator", "branch", "transformer", "area", "zone", "owner"}


def _fields(line: str) -> list[str]:
    # Slashes in quoted bus names belong to the name, slashes outside start comments.
    body = re.match(r"(?:'[^']*'|[^'/])*", line).group()
    return [value.strip() for value in next(csv.reader([body], quotechar="'", skipinitialspace=True, strict=True))]


def _source_records(raw: bytes) -> tuple[dict, dict[str, list[list[str]]]]:
    lines = raw.decode("utf-8-sig").splitlines()
    if len(lines) < 5:
        raise ValueError("A complete text RAW base case is required.")
    header = _fields(lines[0])
    if len(header) < 6 or int(header[0]) != 0 or int(header[2]) not in (32, 33):
        raise ValueError("Export a complete positive-sequence PTI32 or PTI33 base case with frequency.")
    info = {"revision": int(header[2]), "base_mva": float(header[1]), "frequency_hz": float(header[5])}
    if not all(math.isfinite(v) and v > 0 for v in info.values()):
        raise ValueError("Invalid RAW base MVA or frequency.")
    tables: dict[str, list[list[str]]] = {name: [] for name in SECTIONS}
    section = 0
    ended = False
    for line in lines[3:]:
        line = line.strip()
        if line == "Q":
            ended = True
            continue
        if ended:
            if line:
                raise ValueError("Unexpected data after the RAW terminator.")
            continue
        if re.match(r"^0\s+/", line):
            section += 1
        elif not line or section >= len(SECTIONS):
            raise ValueError("Unexpected RAW record or delimiter.")
        elif SECTIONS[section] not in AC_SECTIONS:
            raise ValueError(f"The ANDES replay does not support populated {SECTIONS[section]} records.")
        else:
            tables[SECTIONS[section]].append(_fields(line))
    if not ended or section < 6 or section > len(SECTIONS):
        raise ValueError("Missing or invalid RAW section boundaries or final Q terminator.")
    return info, tables


def _check_subset(tables: dict[str, list[list[str]]]) -> None:
    """Reject devices and controls the pinned importer would omit or simplify."""
    buses = {int(r[0]): int(r[3]) for r in tables["bus"]}
    if (not buses or len(buses) != len(tables["bus"]) or set(buses.values()) - {1, 2, 3}
            or list(buses.values()).count(3) != 1):
        raise ValueError("Replay requires original, unique in-service bus IDs and one swing bus.")
    regulating = []
    for row in tables["generator"]:
        bus = int(row[0])
        if (buses.get(bus) not in (2, 3) or int(row[7]) not in (0, bus)
                or int(row[14]) != 1 or (len(row) > 26 and int(row[26]) != 0)):
            raise ValueError("Replay requires online, locally voltage-regulating synchronous generators.")
        regulating.append(bus)
    if sorted(regulating) != sorted(b for b, kind in buses.items() if kind in (2, 3)):
        raise ValueError("Replay requires one regulating generator per PV or swing bus.")
    if any(any(float(v) != 0 for v in row[7:11]) for row in tables["load"]):
        raise ValueError("Voltage-dependent load components require a separate conversion.")
    if any(any(float(v) != 0 for v in row[9:13]) for row in tables["branch"]):
        raise ValueError("Nonzero branch terminal shunt admittance requires a separate conversion.")
    xf = tables["transformer"]
    if len(xf) % 4:
        raise ValueError("Only complete fixed two-winding transformer records are supported.")
    for i in range(0, len(xf), 4):
        head, _, first, second = xf[i:i + 4]
        if (int(head[2]) != 0 or tuple(map(int, head[4:7])) != (1, 1, 1)
                or float(head[7]) != 0 or float(head[8]) != 0 or float(second[0]) != 1
                or int(first[6]) != 0 or int(first[13]) != 0):
            raise ValueError("Replay requires fixed two-winding transformers on system base, with unit winding-2 tap and zero excitation.")
    # A solver can report convergence after dropping island equations. Every reported bus must
    # have a physical in-service path to the one declared voltage/angle reference.
    adjacent = {bus: set() for bus in buses}
    equipment = [(r, 13) for r in tables["branch"]] + [(r, 11) for r in xf[::4]]
    for row, status_col in equipment:
        a, b, status = int(row[0]), int(row[1]), int(row[status_col])
        if a not in buses or b not in buses or status not in (0, 1):
            raise ValueError("A circuit has an unknown source terminal or service status.")
        if status:
            adjacent[a].add(b)
            adjacent[b].add(a)
    slack = next(bus for bus, kind in buses.items() if kind == 3)
    stack, visited = [slack], {slack}
    while stack:
        new = adjacent[stack.pop()] - visited
        visited.update(new)
        stack.extend(new)
    if len(visited) != len(buses):
        raise ValueError("Every source bus must be connected to the swing bus by in-service circuits.")


def solve_raw(path: Path, pycode_dir: Path | None = None) -> dict:
    """Solve a supported RAW export and report initial-file vs solved voltage at each source bus."""
    import andes
    import numpy as np

    if andes.__version__ != "2.0.0":
        raise ValueError("This RAW replay is qualified for ANDES 2.0.0 in requirements-dynamics.txt.")
    raw = path.read_bytes()
    try:
        info, tables = _source_records(raw)
        _check_subset(tables)
    except (UnicodeError, csv.Error, IndexError, KeyError, ValueError) as exc:
        raise ValueError(f"Unsupported or invalid RAW case: {exc}") from exc
    options = {"no_output": True, "default_config": True, "config_option": ["PQ.pq2z=0", "PV.pv2pq=1"]}
    if pycode_dir is not None:
        options["pycode_path"] = str(pycode_dir)
    # Use the exact bytes checked above. No solver output is written to the source directory.
    with TemporaryDirectory() as scratch:
        staged = Path(scratch) / "interchange.raw"
        staged.write_bytes(raw)
        system = andes.load(str(staged), setup=False, **options)
        if system is None or not system.setup() or not system.PFlow.run() or not system.PFlow.converged:
            raise ValueError("ANDES failed to initialize or converge on this exported case.")
    source_ids = [int(row[0]) for row in tables["bus"]]
    pairs = [(int(r[0]), int(r[1]), int(r[13])) for r in tables["branch"]]
    pairs += [(int(r[0]), int(r[1]), int(r[11])) for r in tables["transformer"][::4]]
    actual = list(zip(system.Line.bus1.v, system.Line.bus2.v, system.Line.u.v, strict=True))
    if (source_ids != list(system.Bus.idx.v) or pairs != actual or len(tables["generator"]) != system.PV.n + system.Slack.n
            or len(tables["load"]) != system.PQ.n or len(tables["fixed shunt"]) != system.Shunt.n):
        raise ValueError("The imported bus IDs, terminal pairs, status or equipment inventory changed.")
    vm, va = np.asarray(system.Bus.v.v), np.rad2deg(system.Bus.a.v)
    initial = np.array([float(r[7]) for r in tables["bus"]])
    if not np.isfinite([vm, va, initial]).all() or np.any(vm <= 0):
        raise ValueError("The solver returned an incomplete voltage solution.")
    return {
        "engine": f"ANDES {andes.__version__}", "method": "Newton AC power flow",
        "scope": "Positive-sequence voltage replay. Native branch flow, ratings, protection and stability require separate checks.",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashlib.sha256(raw).hexdigest(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **info, "options": options["config_option"], "branch_count": len(pairs),
        "source_record_counts": {k: len(v) // (4 if k == "transformer" else 1) for k, v in tables.items() if v},
        "max_voltage_difference_from_raw_state_pu": float(np.abs(vm - initial).max()),
        "buses": [{"bus_id": bus, "name": row[1], "nominal_kv": float(row[2]), "raw_voltage_pu": float(start),
                   "ac_voltage_pu": float(v), "angle_deg": float(a)}
                  for bus, row, start, v, a in zip(source_ids, tables["bus"], initial, vm, va, strict=True)],
    }


def main() -> None:
    """Write a new replay report from an authorized local vendor export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pycode-dir", type=Path)
    args = parser.parse_args()
    try:
        with new_output(args.output) as target:
            result = solve_raw(args.case, args.pycode_dir)
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"RAW replay failed: {exc}\n")
    print(f"Solved {len(result['buses'])} buses and {result['branch_count']} branches. Output {args.output}")


if __name__ == "__main__":
    main()
