"""Intact ACTIVSg2000 thermal feasibility with bounded, distributed loss balancing."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from .activs_source import SOURCE_SHA256, load_activs
from .ieee_benchmark import SOLVER, voltage_screen
from .output_files import new_output

P_TOL = 0.005
CAP_TOL = 1e-6
BAL_TOL = 1e-5


def allocate(p: np.ndarray, low: np.ndarray, high: np.ndarray, apf: np.ndarray,
             delta: float) -> np.ndarray:
    """Share a signed MW change using source participation factors, capping saturated units."""
    if (p.ndim != 1 or not all(a.shape == p.shape for a in (low, high, apf))
            or not np.isfinite(np.r_[p, low, high, apf, delta]).all()
            or (apf < 0).any() or (low > high).any() or (p < low).any() or (p > high).any()):
        raise ValueError("Invalid active-power bounds, schedule or participation inputs.")
    result = p.copy()
    for _ in range(len(p) + 1):
        room = high - result if delta > 0 else result - low
        eligible = (room > 1e-10) & (apf > 0)
        if abs(delta) <= 1e-8:
            return result
        if room[eligible].sum() + 1e-8 < abs(delta):
            raise ValueError("Online units lack the required real-power reserve.")
        weights = apf[eligible] / apf[eligible].sum()
        change = np.sign(delta) * np.minimum(abs(delta) * weights, room[eligible])
        result[eligible] += change
        delta -= change.sum()
    raise RuntimeError("Bounded allocation failed to settle.")


def source_units(path: Path, net: Any) -> dict:
    """Read verified source order, active bounds, participation factors and quadratic costs."""
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
        raise ValueError("Use the pinned MATPOWER 8.1 ACTIVSg2000 source.")
    source = contents.decode("utf-8")
    def table(name: str) -> np.ndarray:
        match = re.search(r"^mpc\." + name + r" = \[\n(.*?)^\];", source, re.M | re.S)
        if match is None:
            raise ValueError(f"Missing source table {name}.")
        return np.loadtxt(StringIO(match[1].replace(";", "")))
    gen, cost = table("gen"), table("gencost")
    if (cost.shape != (len(gen), 7) or (cost[:, 0] != 2).any() or (cost[:, 3] != 3).any()
            or gen[:, 10:20].any()):
        raise ValueError("Probe supports only the pinned rectangular limits, quadratic costs and static snapshots.")
    ids = np.flatnonzero(gen[:, 7] > 0)
    g = gen[ids]
    if (g[:, 20] <= 0).any() or (g[:, 1] < g[:, 9] - CAP_TOL).any() or (g[:, 1] > g[:, 8] + CAP_TOL).any():
        raise ValueError("Invalid source dispatch or participation factors.")
    lut = net._from_ppc_lookups["gen"].loc[ids]
    members = {}
    for kind in ("gen", "sgen", "ext_grid"):
        pos = np.flatnonzero(lut.element_type.to_numpy() == kind)
        rows = lut.element.to_numpy(dtype=int)[pos]
        model = net[kind].loc[rows]
        if not np.allclose(model[["min_p_mw", "max_p_mw", "min_q_mvar", "max_q_mvar"]],
                           g[pos][:, [9, 8, 4, 3]], rtol=0, atol=1e-9):
            raise ValueError("Converted unit bounds differ from the source unit.")
        members[kind] = pos, rows
    if sum(len(i) for i, _ in members.values()) != len(ids):
        raise ValueError("Unmapped source unit.")
    return dict(base_p=g[:, 1], low=g[:, 9], high=g[:, 8], qlow=g[:, 4], qhigh=g[:, 3],
                apf=g[:, 20], costs=cost[ids, -3:], members=members,
                zone=net.bus.loc[g[:, 0].astype(int), "zone"].to_numpy())


def design(net: Any, source: dict, units: dict, seed: int, index: int) -> tuple[np.ndarray, dict]:
    """Draw independent schedules with fixed commitment, topology and site power factors."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    zones, zone_ix = np.unique(net.bus.zone, return_inverse=True)
    load_z = zone_ix[net.bus.index.get_indexer(net.load.bus)]
    unit_z = np.searchsorted(zones, units["zone"])
    system_scale = float(rng.uniform(.90, 1.12))
    relative = rng.uniform(.85, 1.15, len(zones))[load_z] * rng.uniform(.95, 1.05, len(net.load))
    base = net.load.p_mw.to_numpy() * net.load.scaling.to_numpy()
    multipliers = system_scale * relative * base.sum() / (base @ relative)
    net.load["scaling"] *= multipliers
    demand = float(base @ multipliers)
    # Preferences are independent of thermal ratings, branch terminal flows and solved voltages.
    perturb = rng.uniform(-.25, .25, len(zones))[unit_z] + rng.uniform(-.20, .20, len(unit_z))
    pref = np.clip(units["base_p"] + perturb * (units["high"] - units["low"]), units["low"], units["high"])
    target = demand * source["source_total_gen_mw"] / source["source_total_load_mw"]
    p = allocate(pref, units["low"], units["high"], units["apf"], target - pref.sum())
    return p, dict(index=index, system_load_scale=system_scale, demand_mw=demand,
                   site_scale_min=float(multipliers.min()), site_scale_max=float(multipliers.max()))


def solved_units(net: Any, units: dict) -> tuple[np.ndarray, np.ndarray]:
    """Collect solved MW and Mvar in unmodified source generator order."""
    p, q = (np.empty(len(units["base_p"])) for _ in range(2))
    for kind, (pos, rows) in units["members"].items():
        solved = net["res_" + kind].loc[rows]
        p[pos], q[pos] = solved.p_mw, solved.q_mvar
    return p, q


def cost(p: np.ndarray, coeff: np.ndarray) -> float:
    """Evaluate the published quadratic generation costs for already committed units."""
    return float(np.sum((coeff[:, 0] * p + coeff[:, 1]) * p + coeff[:, 2]))


def screen(net: Any, units: dict, p: np.ndarray, q: np.ndarray, record: dict) -> None:
    """Require all unit rectangles, nodal balance, complete bus and branch solutions."""
    vm = net.res_bus.loc[net.bus.index, "vm_pu"].to_numpy()
    if not np.isfinite(np.r_[p, q, vm]).all() or (vm <= 0).any():
        record["status"] = "incomplete"
        return
    p_defect = np.maximum.reduce([units["low"] - p, p - units["high"], np.zeros_like(p)])
    q_defect = np.maximum.reduce([units["qlow"] - q, q - units["qhigh"], np.zeros_like(q)])
    record.update(p_outside_units=int((p_defect > CAP_TOL).sum()), q_outside_units=int((q_defect > CAP_TOL).sum()),
                  max_p_defect_mw=float(p_defect.max()), max_q_defect_mvar=float(q_defect.max()))
    if max(p_defect) > CAP_TOL or max(q_defect) > CAP_TOL:
        record["status"] = "outside_unit_capability"
        return
    balance = np.zeros((len(vm), 2))
    for kind, sign in (("gen", -1), ("sgen", -1), ("ext_grid", -1), ("load", 1), ("shunt", 1)):
        tab = net[kind].loc[net[kind].in_service]
        np.add.at(balance, net.bus.index.get_indexer(tab.bus),
                  sign * net["res_" + kind].loc[tab.index, ["p_mw", "q_mvar"]].to_numpy())
    loading = []
    for kind in ("line", "impedance"):
        tab = net[kind]
        results = net["res_" + kind].loc[tab.index]
        mva = []
        for side in ("from", "to"):
            power = results[[f"p_{side}_mw", f"q_{side}_mvar"]].to_numpy()
            mva.append(np.linalg.norm(power, axis=1))
            np.add.at(balance, net.bus.index.get_indexer(tab[f"{side}_bus"]), power)
        loading.append(np.maximum(*mva) * 100 / tab.source_rate_a_mva.to_numpy())
    rates = np.concatenate(loading)
    record.update(max_bus_mw_mismatch=float(np.max(abs(balance[:, 0]))),
                  max_bus_mvar_mismatch=float(np.max(abs(balance[:, 1]))))
    if not np.isfinite(rates).all() or not np.isfinite(balance).all():
        record["status"] = "incomplete"
        return
    if np.max(abs(balance)) > BAL_TOL:
        record["status"] = "nodal_balance_failure"
        return
    flags, mask = voltage_screen(vm, net.bus.vn_kv.to_numpy(), False)
    record.update(status="accepted", monitored_branches=len(rates), thermal_flags=int((rates > 100 + 1e-8).sum()),
                  max_loading_percent=float(rates.max()), voltage_flags=int(flags[mask].sum()),
                  min_monitored_vm_pu=float(vm[mask].min()), max_monitored_vm_pu=float(vm[mask].max()),
                  unit_cost_per_hour=cost(p, units["costs"]),
                  positive_branch_indices=np.flatnonzero(rates > 100 + 1e-8).tolist())


def solve(net: Any, units: dict, p: np.ndarray, record: dict) -> None:
    """Balance AC losses across bounded active units until the angle-reference correction settles."""
    import pandapower as pp
    initial = p.copy()
    pos, _ = units["members"]["ext_grid"]
    if len(pos) != 1:
        raise ValueError("A single angle-reference unit is required.")
    ref = pos[0]
    record["balancing_rounds"] = 0
    for iteration in range(1, 9):
        for kind in ("gen", "sgen"):
            indices, rows = units["members"][kind]
            net[kind].loc[rows, "p_mw"] = p[indices]
        try:
            pp.runpp(net, **SOLVER)
        except pp.LoadflowNotConverged:
            record["status"] = "ac_nonconverged"
            return
        record["balancing_rounds"] = iteration
        actual, q = solved_units(net, units)
        delta = actual[ref] - p[ref]
        if not net.converged or not np.isfinite(delta):
            record["status"] = "incomplete"
            return
        record["final_reference_mismatch_mw"] = float(delta)
        if abs(delta) <= P_TOL:
            record["participating_units_moved_since_initial_schedule"] = int((abs(actual - initial) > 1e-4).sum())
            screen(net, units, actual, q, record)
            return
        try:
            p = allocate(p, units["low"], units["high"], units["apf"], float(delta))
        except ValueError:
            record["status"] = "insufficient_balancing_reserve"
            return
    record["status"] = "distributed_balance_nonconverged"


def summarize(records: list[dict]) -> dict:
    """Count accepted scenarios, branch coverage and coincidence with the independent voltage screen."""
    accepted = [r for r in records if r["status"] == "accepted"]
    summary = dict(status_counts=dict(Counter(r["status"] for r in records)))
    for label, subset in (("accepted", accepted), ("also_in_voltage_band", [r for r in accepted if r["voltage_flags"] == 0])):
        summary[label] = dict(scenarios=len(subset), positive_scenarios=sum(r["thermal_flags"] > 0 for r in subset),
            monitored_branch_observations=sum(r["monitored_branches"] for r in subset),
            positive_branch_observations=sum(r["thermal_flags"] for r in subset),
            peak_loading_percent=max((r["max_loading_percent"] for r in subset), default=None))
    return summary


def main() -> None:
    """Run bounded cases and write one auditable JSON report."""
    import pandapower as pp
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-file", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--start-index", type=int, default=0, help="First independent group index in this shard.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.groups < 1 or min(args.seed, args.start_index) < 0:
        parser.error("groups must be positive and seed nonnegative")
    if args.output.exists():
        parser.error("Use a new report path. Existing files are preserved.")
    start = time.perf_counter()
    base, source = load_activs(args.case_file)
    units = source_units(args.case_file, base)
    records = []
    for index in range(args.start_index, args.start_index + args.groups):
        net = deepcopy(base)
        p, record = design(net, source, units, args.seed, index)
        solve(net, units, p, record)
        records.append(record)
        if len(records) % 12 == 0:
            print(json.dumps({"groups_complete":len(records), **summarize(records)}), flush=True)
    report = dict(executed_at=datetime.now(timezone.utc).isoformat(), source=source, seed=args.seed,
                  groups=args.groups, software=dict(pandapower=pp.__version__, numpy=np.__version__),
                  probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_case_cost_per_hour=cost(units["base_p"], units["costs"]),
                  screened_branches_per_accepted=3206, screened_buses_above_100kv=1551,
                  summary=summarize(records), elapsed_seconds=time.perf_counter()-start, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with new_output(args.output) as tmp:
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
