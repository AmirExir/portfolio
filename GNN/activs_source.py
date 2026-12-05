"""Non-executing import of the pinned, entirely synthetic MATPOWER 8.1 ACTIVSg2000 case."""
from __future__ import annotations

import hashlib
from copy import deepcopy
from io import StringIO
from pathlib import Path
import re
from typing import Any

import numpy as np

SOURCE_URL = "https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case_ACTIVSg2000.m"
SOURCE_SHA256 = "8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b"


def load_activs(path: Path) -> tuple[Any, dict]:
    """Verify all source IDs, branch endpoints, terminal flows and operating statuses."""
    from pandapower import runpp
    from pandapower.converter import from_ppc

    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
        raise ValueError("ACTIVSg2000 requires the unmodified MATPOWER 8.1 file matching the published study hash.")
    source = contents.decode("utf-8")
    # Parse only the known numeric power-flow tables. No MATLAB code is executed.
    tables = {}
    for name in ("bus", "branch", "gen"):
        body = re.search(r"^mpc\." + name + r" = \[\n(.*?)^\];", source, re.MULTILINE | re.DOTALL)
        if body is None:
            raise ValueError(f"Missing pinned MATPOWER table {name}.")
        tables[name] = np.loadtxt(StringIO(body[1].replace(";", "")))
    if "mpc.baseMVA = 100;" not in source or "mpc.version = '2';" not in source:
        raise ValueError("Unexpected source MVA base or case format.")
    bus, branch, gen = tables["bus"], tables["branch"], tables["gen"]
    net = from_ppc({**tables, "version": "2", "baseMVA": 100.0}, f_hz=60)
    ids = bus[:, 0].astype(int)
    if (len(bus) != 2000 or len(branch) != 3206 or len(gen) != 544 or
            not np.array_equal(net.bus.index, ids) or not np.array_equal(net.bus.vn_kv, bus[:, 9]) or
            not np.all(branch[:, 10] == 1) or not np.all(branch[:, 5] > 0)):
        raise ValueError("Unexpected ACTIVSg2000 inventory, bus indexing or source ratings.")
    gen_map = net._from_ppc_lookups["gen"]
    for kind, rows in gen_map.groupby("element_type"):
        units = net[kind].loc[rows.element]
        if (not np.array_equal(units.bus, gen[rows.index, 0])
                or not np.array_equal(units.in_service, gen[rows.index, 7] != 0)):
            raise ValueError("Generator locations or statuses changed during conversion.")
    runpp(net, enforce_q_lims=True, numba=False, init="dc", max_iteration=50, tolerance_mva=1e-8,
          calculate_voltage_angles=True)
    if not net.converged or not np.isfinite(net.res_bus.vm_pu).all():
        raise ValueError("Converted intact ACTIVSg2000 reference did not solve completely.")
    internal = net._ppc["internal"]
    ref_voltage = bus[:, 7] * np.exp(1j * np.deg2rad(bus[:, 8]))
    lookup = net._pd2ppc_lookups["bus"]
    voltage = np.empty(len(bus), dtype=complex)
    voltage[lookup[ids]] = ref_voltage
    terminals = net._ppc["branch"][:, :2].astype(int)
    sf = 100 * voltage[terminals[:, 0]] * np.conj(internal["Yf"] @ voltage)
    st = 100 * voltage[terminals[:, 1]] * np.conj(internal["Yt"] @ voltage)
    converted = np.column_stack([sf.real, sf.imag, st.real, st.imag])
    source_order = np.empty_like(converted)
    lookup_table = net._from_ppc_lookups["branch"]
    if set(lookup_table.element_type) != {"line", "impedance"}:
        raise ValueError("Unexpected converted branch model types for the pinned case.")
    for kind, rows in lookup_table.groupby("element_type"):
        offset, _ = net._pd2ppc_lookups["branch"][kind]
        ix = offset + net[kind].index.get_indexer(rows.element)
        if not np.array_equal(terminals[ix], lookup[branch[rows.index, :2].astype(int)]):
            raise ValueError(f"Source terminal orientation or identity changed for {kind}.")
        source_order[rows.index] = converted[ix]
        net[kind].loc[rows.element, "source_rate_a_mva"] = branch[rows.index, 5]
        net[kind].loc[rows.element, "source_branch_row"] = rows.index.to_numpy()
    # Published snapshot records terminal MW/Mvar to 0.01 and rounds |V| and angle.
    error = np.abs(source_order - branch[:, 13:17]).max(axis=0)
    if not np.isfinite(error).all() or max(error) > 0.02:
        raise ValueError(f"Converted admittance disagrees with published terminal powers: {error.tolist()}")
    source_online = gen[:, 7] != 0
    slack_id = net.ext_grid.bus.iloc[0]
    return net, {
        "release": "MATPOWER 8.1; ACTIVSg2000 2018-08-09", "url": SOURCE_URL,
        "case_sha256": SOURCE_SHA256, "base_mva": net.sn_mva, "frequency_hz": net.f_hz,
        "intact_q_limited_base_vm_max_difference_from_published_pu": float(np.max(np.abs(net.res_bus.vm_pu - bus[:, 7]))),
        "published_voltage_replay_max_errors_pf_mw_qf_mvar_pt_mw_qt_mvar": error.tolist(),
        "branch_model": "All 3206 source rows kept. 2359 line elements, 847 cross-voltage unit-tap source branches represented by pandapower impedance elements.",
        "normal_rating_range_mva": [float(branch[:, 5].min()), float(branch[:, 5].max())],
        "rate_b_rate_c_all_zero": bool((branch[:, 6:8] == 0).all()),
        "source_active_generators": int(source_online.sum()),
        "source_total_load_mw": float(bus[:, 2].sum()), "source_total_gen_mw": float(gen[source_online, 1].sum()),
        "source_slack_gen_mw": float(gen[(gen[:, 0] == slack_id) & source_online, 1].sum()),
    }


def schedule_activs(net: Any, source: dict, scale: float, rng: np.random.Generator) -> None:
    """Set local P/Q loads and spread required MW redispatch over available unit headroom."""
    net.load["scaling"] *= scale * rng.uniform(0.97, 1.03, len(net.load))
    # No commitment changes. Share MW changes in proportion to available capacity.
    demand = (net.load.p_mw * net.load.scaling).sum()
    target = demand * source["source_total_gen_mw"] / source["source_total_load_mw"] - source["source_slack_gen_mw"]
    members = [(t, t.index[t.in_service]) for t in (net.gen, net.sgen)]
    scheduled = np.concatenate([t.loc[i, "p_mw"] for t, i in members])
    low = np.concatenate([t.loc[i, "min_p_mw"] for t, i in members])
    high = np.concatenate([t.loc[i, "max_p_mw"] for t, i in members])
    scheduled = np.clip(scheduled, low, high)
    delta = target - scheduled.sum()
    room = high - scheduled if delta >= 0 else scheduled - low
    if not np.isfinite(room).all() or abs(delta) > room.sum():
        raise ValueError("Synthetic commitment lacks the requested redispatch headroom.")
    if delta:
        scheduled += delta * room / room.sum()
    start = 0
    for table, indices in members:
        table.loc[indices, "p_mw"] = scheduled[start:start + len(indices)]
        start += len(indices)


def sample_group(base: Any, source: dict, seed: int, index: int) -> tuple[Any, float, int]:
    """Construct one reproducible scheduled group and its sampled line opening without solving."""
    if min(seed, index) < 0:
        raise ValueError("Seed and scenario index must be nonnegative.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    net = deepcopy(base)
    scale = float(rng.uniform(0.90, 1.10))
    schedule_activs(net, source, scale, rng)
    outage = int(rng.choice(net.line.index[net.line.in_service]))
    return net, scale, outage
