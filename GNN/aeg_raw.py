"""Editable, fixed-control PSS®E RAW cases using the repository's PTI32/33 acceptance checks."""
from __future__ import annotations

import csv

import numpy as np

from .aeg_case import AegCase, _complete, _from_tables, _mark_generators
from .aeg_matpower import _check_inputs
from .raw_interchange import _check_subset, _source_records


def _key(kind: str, *parts: str | int) -> str:
    values = [str(v).strip() for v in parts]
    if any(not v or ":" in v for v in values):
        raise ValueError("Source circuit and device identifiers must be nonempty and unambiguous.")
    return ":".join([kind, *values])


def load_raw(name: str, data: bytes, digest: str) -> AegCase:
    """Build a balanced fixed-tap case, retaining source IDs for each load, shunt, unit and circuit."""
    import pandapower as pp

    try:
        header, records = _source_records(data)
        _check_subset(records)
        rows = records["bus"]
        bus = np.zeros((len(rows), 13))
        for i, r in enumerate(rows):
            bus[i, [0, 1, 6, 7, 8, 9, 10]] = [r[j] for j in (0, 3, 4, 7, 8, 2, 5)]
            bus[i, 11:13] = r[9:11] if len(r) >= 11 else (2.0, 0.01)  # Unused OPF placeholders
        gen = np.asarray([[r[j] for j in (0, 2, 3, 4, 5, 6, 8, 14, 16, 17)] for r in records["generator"]], dtype=float)
        gen_keys = [_key("generator", int(r[0]), r[1]) for r in records["generator"]]
        branches, branches_keys, kinds, circuit_ids = [], [], [], []
        for r in records["branch"]:
            branches.append([r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], 0, 0, r[13], -360, 360])
            branches_keys.append(_key("line", int(r[0]), int(r[1]), r[2]))
            kinds.append("Line")
            circuit_ids.append(r[2].strip())
        xf = records["transformer"]
        for index in range(0, len(xf), 4):
            r, z, w1, _ = xf[index:index + 4]
            branches.append([r[0], r[1], z[0], z[1], 0, w1[3], w1[4], w1[5], w1[0], w1[2], r[11], -360, 360])
            branches_keys.append(_key("transformer", int(r[0]), int(r[1]), r[3]))
            kinds.append("Transformer")
            circuit_ids.append(r[3].strip())
        if not branches:
            raise ValueError("A complete RAW case with at least one circuit is required.")
        tables = {"bus": bus, "branch": np.array(branches, dtype=float), "gen": gen, "baseMVA": header["base_mva"],
                  "bus_name": [r[1] for r in records["bus"]]}
        if not all(np.isfinite(tables[k]).all() for k in ("bus", "branch", "gen")):
            raise ValueError("Non-finite electrical inputs.")
        _check_inputs(tables)
        net, buses, circuits = _from_tables(tables, header["frequency_hz"])
        circuits["branch_id"], circuits["kind"], circuits["circuit_id"] = branches_keys, kinds, circuit_ids
        _mark_generators(net, gen_keys)
        for gen_id, key in zip(records["generator"], net._from_ppc_lookups["gen"].itertuples(), strict=True):
            net[key.element_type].at[int(key.element), "source_device_id"] = gen_id[1].strip()
        for kind in ("load", "fixed shunt"):
            for r in records[kind]:
                b, device_id, status = int(r[0]), r[1].strip(), int(r[2])
                if b not in net.bus.index or status not in (0, 1):
                    raise ValueError(f"Invalid {kind} terminal or service status.")
                if kind == "load":
                    # Later RAW revisions add nonzero distributed generation fields; these
                    # cannot be discarded when representing the row as a constant-PQ load.
                    if len(r) > 14 and any(float(v or 0) != 0 for v in r[14:16]):
                        raise ValueError("A RAW load includes embedded distributed generation.")
                    p, q = float(r[5]), float(r[6])
                    maker, table = pp.create_load, "load"
                else:
                    p, q = float(r[3]), -float(r[4])
                    maker, table = pp.create_shunt, "shunt"
                if not np.isfinite([p, q]).all():
                    raise ValueError(f"Non-finite {kind} demand or shunt admittance.")
                maker(net, b, p_mw=p, q_mvar=q, name=device_id, in_service=bool(status),
                      source_key=_key(table, b, device_id), source_device_id=device_id)
    except (UnicodeError, csv.Error, IndexError, KeyError, ValueError) as exc:
        raise ValueError(f"Unsupported or invalid editable RAW case: {exc}") from exc
    return _complete("upload-" + digest, name, digest, net, buses, circuits,
                     (f"PTI RAW revision {header['revision']}, {header['base_mva']:g} MVA and {header['frequency_hz']:g} Hz from the header.",
                      "Positive-sequence, constant-PQ loads, local voltage regulators, fixed shunts and fixed two-winding taps. Individual RAW circuit and device IDs are retained.",
                      "Bus and branch coordinates are schematic. Automatic area interchange, protection, sequence data and dynamic models are outside this solve."))
