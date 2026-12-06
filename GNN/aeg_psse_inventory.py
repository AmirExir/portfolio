"""Read source-numbered equipment from modern PSS/E cases without adapting their electrical models."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from importlib.metadata import version
import json
import math
from pathlib import Path
import re

from .aeg_matpower import MAX_UPLOAD_BYTES
from .aeg_scenario import _read_json
from .raw_interchange import _fields


_FIELDS = {"bus": ("ibus", "name", "baskv", "ide"), "acline": ("ibus", "jbus", "ckt", "stat"),
           "transformer": ("ibus", "jbus", "kbus", "ckt", "stat"),
           "load": ("ibus", "loadid", "stat", "pl", "ql")}
_RAW_POS = {"bus": (0, 1, 2, 3), "acline": (0, 1, 2, 23), "transformer": (0, 1, 2, 3, 11),
            "load": (0, 1, 2, 5, 6)}
_SECTIONS = {"BUS": "bus", "LOAD": "load", "NON-TRANSFORMER BRANCH": "acline", "BRANCH": "acline",
             "NONTRANSFORMER BRANCH": "acline", "TRANSFORMER": "transformer"}


def _raw_header(data: bytes) -> tuple[int, list[str]]:
    for index, line in enumerate(BytesIO(data)):
        line = line.decode("utf-8-sig").strip()
        if line and not line.startswith("@!"):
            return index, _fields(line)
    raise ValueError("Missing RAW case identification record.")


def _rawx_fields(table: dict) -> tuple[list[str], list]:
    fields = [name.lower() for name in table["fields"]]
    rows = table["data"]
    if len(fields) != len(set(fields)) or not isinstance(rows, list):
        raise ValueError("Duplicate RAWX fields or invalid data array.")
    return fields, rows


def modern_revision(filename: str, data: bytes) -> int | None:
    """Identify uncompressed RAW 34/35 and RAWX 35 from the file's declared revision."""
    ext = Path(filename).suffix.lower()
    if ext not in (".raw", ".rawx"):
        return None
    if not 0 < len(data) <= MAX_UPLOAD_BYTES:
        raise ValueError("Modern PSS/E inspection accepts a nonempty file up to 8 MiB.")
    try:
        if ext == ".raw":
            _, head = _raw_header(data)
            revision = int(head[2])
            if revision in (34, 35) and _integer(head[0]) != 0:
                raise ValueError("A complete RAW base case is required for source inspection.")
            return revision if revision in (34, 35) else None
        fields, case = _rawx_fields(_read_json(data)["network"]["caseid"])
        if len(case) != len(fields) or case[fields.index("rev")] != 35:
            raise ValueError("Expected revision 35 in the RAWX caseid record.")
        if "ic" in fields and _integer(case[fields.index("ic")]) != 0:
            raise ValueError("A complete RAWX base case is required for source inspection.")
        return 35
    except (csv.Error, ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Cannot identify the PSS/E source revision. {exc}") from exc


def _raw_tables(data: bytes) -> tuple[dict, list[str]]:
    tables = {name: [] for name in _FIELDS}
    section = ""
    populated = set()
    winding_lines = 0
    ended = False
    header_line, _ = _raw_header(data)
    for line in data.decode("utf-8-sig").splitlines()[header_line + 3:]:
        line = line.strip()
        if not line or line.startswith("@!"):
            continue
        if ended:
            raise ValueError("Unexpected records after the RAW terminator.")
        boundary = re.match(r"^0\s*(?:,\s*)?/", line)
        if boundary or line.upper() == "Q":
            if winding_lines:
                raise ValueError("Incomplete transformer continuation records.")
            if line.upper() == "Q":
                ended = True
            else:
                closed = re.search(r"\bEND OF\s+(.+?)\s+DATA\b", line, re.I)
                if closed and section:
                    expected, actual = _SECTIONS.get(section), _SECTIONS.get(closed[1].upper())
                    if expected != actual and (expected or actual):
                        raise ValueError("Opening and closing RAW section labels disagree.")
                match = re.search(r"\bBEGIN\s+(.+?)\s+DATA\b", line, re.I)
                section = match[1].upper() if match else ""
            continue
        selected = _SECTIONS.get(section)
        if selected is None:
            populated.add(section or "unlabelled/system-wide records")
            continue
        if winding_lines:
            winding_lines -= 1
            continue
        row = _fields(line)
        if selected == "transformer":
            winding_lines = 4 if int(row[2]) else 3
        tables[selected].append([row[i] for i in _RAW_POS[selected]])
    if not ended:
        raise ValueError("Missing final RAW Q terminator.")
    return tables, sorted(populated)


def _rawx_tables(data: bytes) -> tuple[dict, list[str]]:
    network = _read_json(data)["network"]
    tables = {name: [] for name in _FIELDS}
    populated = []
    for key, table in network.items():
        if key == "caseid":
            continue
        fields, rows = _rawx_fields(table)
        if not rows:
            continue
        if key not in _FIELDS:
            populated.append(key)
            continue
        order = [fields.index(name) for name in _FIELDS[key]]
        for row in rows:
            if not isinstance(row, list) or len(row) != len(fields):
                raise ValueError(f"Misaligned RAWX {key} record.")
            tables[key].append([row[i] for i in order])
    return tables, populated


def _integer(value: object) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[+-]?\d+", str(value).strip()):
        raise ValueError(f"Expected an integer source field, found {value!r}.")
    return int(value)


def _id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing textual source circuit or load ID.")
    return value.strip()


def _number(value: object) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError("Expected a finite numeric source field.")
    return float(value)


def inspect_modern_case(filename: str, data: bytes) -> dict:
    """Read original IDs and verify decoded AC terminal multiplicities against pinned PowerIO."""
    import powerio

    revision = modern_revision(filename, data)
    if revision is None or version("powerio") != "0.12.5":
        raise ValueError("This inspection requires a modern PSS/E case and PowerIO 0.12.5.")
    fmt = Path(filename).suffix.lower()[1:]
    try:
        tables, outside = _rawx_tables(data) if fmt == "rawx" else _raw_tables(data)
        parsed = powerio.parse(data, format="psse-rawx" if fmt == "rawx" else "psse")
        network = parsed.value
        buses = [dict(bus_id=_integer(i), name=str(name).strip(), nominal_kv=_number(kv), source_type=_integer(ide))
                 for i, name, kv, ide in tables["bus"]]
        ids = {b["bus_id"] for b in buses}
        if (not ids or min(ids) <= 0 or len(ids) != len(buses)
                or Counter(r["id"] for r in network.buses) != Counter(b["bus_id"] for b in buses)):
            raise ValueError("PowerIO and the source records disagree on bus identities.")
        if any(b["source_type"] not in (1, 2, 3, 4) for b in buses):
            raise ValueError("Unrecognized source bus type.")
        branches = []
        for kind in ("acline", "transformer"):
            for i, j, *other in tables[kind]:
                k = _integer(other[0]) if kind == "transformer" else 0
                ends = [_integer(i), _integer(j)] + ([k] if k else [])
                circuit, status = _id(other[-2]), _integer(other[-1])
                if not set(ends) <= ids or len(set(ends)) != len(ends):
                    raise ValueError("Unresolved or repeated AC circuit terminal.")
                if status not in (range(5) if k else (0, 1)):
                    raise ValueError("Unrecognized source circuit status.")
                branches.append(dict(kind="Line" if kind == "acline" else "Transformer", from_bus=ends[0],
                                     to_bus=ends[1], third_bus=k or None, circuit_id=circuit, source_status=status,
                                     status={0: "Out of service", 1: "In service"}.get(status, f"RAW status {status}")))
        keys = [(r["kind"], *sorted(i for i in (r["from_bus"], r["to_bus"], r["third_bus"]) if i is not None),
                 r["circuit_id"]) for r in branches]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate source circuit identity.")
        source_ends = Counter(tuple(sorted(i for i in (r["from_bus"], r["to_bus"], r["third_bus"]) if i is not None))
                              for r in branches)
        decoded = Counter(tuple(sorted((r["from_id"], r["to_id"]))) for r in network.branches)
        decoded.update(tuple(sorted(w["bus"] for w in r["windings"])) for r in network.transformers_3w)
        if source_ends != decoded:
            raise ValueError("AC terminal identities or parallel-circuit counts disagree with PowerIO.")
        loads = [dict(bus_id=_integer(i), load_id=_id(uid), source_status=_integer(status),
                      p_mw=_number(p), q_mvar=_number(q)) for i, uid, status, p, q in tables["load"]]
        if any(row["source_status"] not in (0, 1) for row in loads):
            raise ValueError("Unrecognized source load status.")
        if (any(row["bus_id"] not in ids for row in loads) or
                len({(row["bus_id"], row["load_id"]) for row in loads}) != len(loads)):
            raise ValueError("Source load identity is ambiguous or its bus is missing.")
        if Counter(r["bus_id"] for r in loads) != Counter(r["bus"] for r in network.loads):
            raise ValueError("Source and decoded load counts disagree by bus.")
    except (powerio.PowerIOError, csv.Error, AttributeError, IndexError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Could not verify the original PSS/E inventory. {exc}") from exc
    return dict(filename=Path(filename).name, format=fmt, revision=revision, sha256=sha256(data).hexdigest(),
                base_mva=network.base_mva, buses=buses, branches=branches, loads=loads,
                inspected_utc=datetime.now(timezone.utc).isoformat(), reader="PowerIO 0.12.5",
                other_sections=outside, diagnostics=[d.message for d in parsed.diagnostics])


def _ends(circuit: dict) -> tuple[int, ...]:
    return tuple(i for i in (circuit["from_bus"], circuit["to_bus"], circuit["third_bus"]) if i is not None)


def source_schematic(report: dict, *, bus: int | None = None, circuit_index: int | None = None,
                     hops: int = 0) -> tuple[str, set[int], int]:
    """Draw all terminals of each included source circuit, with one junction per three-winding unit."""
    buses, circuits = report["buses"], report["branches"]
    all_ids = {row["bus_id"] for row in buses}
    if bus is not None and (bus not in all_ids or circuit_index is not None):
        raise ValueError("Select one source bus or one circuit.")
    if circuit_index is not None and not 0 <= circuit_index < len(circuits):
        raise ValueError("The selected source circuit is unavailable.")
    if hops not in (0, 1, 2, 3):
        raise ValueError("Select between zero and three expansion hops.")
    if circuit_index is not None:
        visible = set(_ends(circuits[circuit_index]))
    else:
        visible = {bus} if bus is not None else all_ids
    for _ in range(hops):
        growing = [r for r in circuits if visible.intersection(_ends(r))]
        visible = visible.union(*(set(_ends(r)) for r in growing))
    diagram = ['graph source {', 'graph [rankdir=LR, bgcolor="transparent", overlap=false];',
               'node [shape=box, style=filled, fillcolor="#edf4ee", color="#547363", fontcolor="#152e25"];',
               'edge [fontcolor="#596e68", fontsize=10];']
    for row in buses:
        uid = row["bus_id"]
        if uid in visible:
            offline = row["source_type"] == 4
            label = json.dumps(f"{uid}  {row['name']}" + (" (isolated)" if offline else ""), ensure_ascii=False)
            style = ', style="filled,dashed", fillcolor="#e4e4e4"' if offline else ""
            diagram.append(f'b{uid} [label={label}{style}];')
    shown = 0
    for n, row in enumerate(circuits):
        ends = _ends(row)
        if (not set(ends) <= visible or
                (circuit_index is not None and hops == 0 and n != circuit_index)):
            continue
        shown += 1
        label = json.dumps(f"{row['kind']} {row['circuit_id']}", ensure_ascii=False)
        color = "#bd5f42" if row["source_status"] == 0 else "#486a70"
        style = "dashed" if row["source_status"] == 0 else "solid"
        if len(ends) == 3:
            diagram.append(f't{n} [shape=diamond, fillcolor="#f3dfad", label={label}];')
            for i, terminal in enumerate(ends, 1):
                # Status 2, 3 or 4 opens winding 2, 3 or 1 respectively.
                winding_open = row["source_status"] in (0, {1: 4, 2: 2, 3: 3}[i])
                edge_style = "dashed" if winding_open else "solid"
                diagram.append(f'b{terminal} -- t{n} [style={edge_style}, color="{color}", label="W{i}"];')
        else:
            diagram.append(f'b{ends[0]} -- b{ends[1]} [style={style}, color="{color}", label={label}];')
    diagram.append("}")
    return "\n".join(diagram), visible, shown


def render_inventory(report: dict) -> None:
    """Display verified source AC terminals, equipment IDs and circulating-file status fields."""
    import pandas as pd
    import streamlit as st

    buses, branches = pd.DataFrame(report["buses"]), pd.DataFrame(report["branches"])
    st.caption(f"PSS®E {report['format'].upper()} revision {report['revision']} · {len(buses):,} source buses · "
               f"{len(branches):,} AC circuits · {len(report['loads']):,} loads · {report['base_mva']:g} MVA base")
    st.info("Source inventory and topology. Power flow, GNN screening and contingency results require a case validated for an AEGLab solver.")
    key = "psse_view_" + report["sha256"]
    modes = ["Whole case", "Bus neighborhood"] + (["Circuit"] if len(branches) else [])
    mode = st.radio("Schematic extent", modes, horizontal=True, index=int(len(buses) > 150), key=key)
    bus = circuit = None
    hops = 0
    if mode != "Whole case":
        left, right = st.columns([3, 1])
        if mode == "Bus neighborhood":
            names = dict(zip(buses.bus_id, buses.name, strict=True))
            bus = left.selectbox("Source bus", list(names), format_func=lambda i: f"{i} · {names[i]}", key=key+"_b")
        else:
            def circuit_name(i: int) -> str:
                r = report["branches"][i]
                return f"{r['kind']} {' – '.join(map(str, _ends(r)))} · {r['circuit_id']}"
            circuit = left.selectbox("Source circuit", range(len(branches)), format_func=circuit_name, key=key+"_c")
        hops = right.selectbox("Expansion hops", (0, 1, 2, 3), index=int(mode == "Bus neighborhood"), key=key+mode)
    dot, visible, count = source_schematic(report, bus=bus, circuit_index=circuit, hops=hops)
    st.caption(f"{len(visible):,} of {len(buses):,} buses · {count:,} of {len(branches):,} AC circuits. Transformer diamonds connect the actual three winding buses. Dashed connections indicate a source outage.")
    st.graphviz_chart(dot, use_container_width=True)
    for title, table in (("Buses", buses), ("AC circuits", branches), ("Loads · constant-power PL (MW) and QL (Mvar)", pd.DataFrame(report["loads"]))):
        with st.expander(title):
            st.dataframe(table, hide_index=True, use_container_width=True)
    if report["other_sections"]:
        st.caption("Other populated source sections outside this view include " + ", ".join(report["other_sections"]) + ".")
    with st.expander("Inspection provenance"):
        st.text(f"{report['reader']} · {report['inspected_utc']}\nSource SHA-256  {report['sha256']}")
    for msg in report["diagnostics"]:
        st.warning(msg)
