"""Fixed-topology and sampled single-line AC studies on public IEEE test networks."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .gnn_clean import train_gnn_multi_graph
from .output_files import new_output
from .activs_source import load_activs, sample_group
from .base_voltage_study import compare as compare_voltage_context, reference_features

CASES = ("case24_ieee_rts", "case118", "case300", "activsg2000")
BUS_FEATURES = ["nominal_kv", "active_branch_count", "load_mw", "load_mvar", "scheduled_gen_mw",
                "scheduled_static_q_mvar", "is_voltage_controlled", "voltage_setpoint_pu",
                "is_reference", "is_post_line_opening", "system_scale"]
SOLVER = dict(algorithm="nr", init="dc", max_iteration=50, tolerance_mva=1e-8, numba=False,
              enforce_q_lims=True, check_connectivity=True, calculate_voltage_angles=True, run_control=False)
GUIDE = "https://www.ercot.com/files/docs/2026/11/30/December-1-2026-Planning-Guide.pdf#page=46"


def voltage_screen(vm: np.ndarray, nominal_kv: np.ndarray, post: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return benchmark outside-band flags and the strictly-above-100-kV monitoring mask."""
    if vm.shape != nominal_kv.shape or not np.isfinite(vm).all() or (vm <= 0).any():
        raise ValueError("Voltage screening requires aligned positive finite solved bus voltages.")
    if not np.isfinite(nominal_kv).all() or (nominal_kv <= 0).any():
        raise ValueError("Supply all nominal bus voltages in kV.")
    lower = 0.90 if post else 0.95
    return (vm < lower - 1e-8) | (vm > 1.05 + 1e-8), nominal_kv > 100


def _schedule(net: Any, scale: float, rng: np.random.Generator) -> None:
    load_factor = scale * rng.uniform(0.95, 1.05, len(net.load))
    net.load["scaling"] = net.load.scaling * load_factor
    for equipment in (net.gen, net.sgen):
        schedule = equipment.p_mw * scale
        for column, bound in (("min_p_mw", "lower"), ("max_p_mw", "upper")):
            if column in equipment:
                schedule = schedule.clip(**{bound: equipment[column]})
        equipment["p_mw"] = schedule


def _rts_dispatch(net: Any, scale: float, rng: np.random.Generator) -> None:
    """Distribute demand and committed MW across RTS-24 within declared unit limits."""
    demand = (net.load.p_mw * net.load.scaling).to_numpy()
    weights = rng.uniform(0.55, 1.45, len(demand))
    total_load = demand.sum() * scale
    net.load["scaling"] *= weights * total_load / np.dot(weights, demand)
    units = pd.concat((net.gen, net.sgen), ignore_index=True)
    lower, upper = units.min_p_mw.to_numpy(), units.max_p_mw.to_numpy()
    slack = net.ext_grid.iloc[0]
    desired_slack = slack.min_p_mw + rng.uniform(0.25, 0.75) * (slack.max_p_mw - slack.min_p_mw)
    remaining = total_load * 1.025 - desired_slack - lower.sum()
    if not 0 <= remaining <= (upper - lower).sum():
        raise ValueError("RTS-24 sampled MW request lies outside the committed dispatch range.")
    dispatch = lower.copy()
    for i in rng.permutation(len(units)):
        increment = min(remaining, upper[i] - lower[i])
        dispatch[i] += increment
        remaining -= increment
    net.gen["p_mw"] = dispatch[:len(net.gen)]
    net.sgen["p_mw"] = dispatch[len(net.gen):]


def _features(net: Any, scale: float, post: bool) -> tuple[np.ndarray, torch.Tensor, np.ndarray, np.ndarray]:
    line = net.line.loc[net.line.in_service]
    trafo = net.trafo.loc[net.trafo.in_service]
    impedance = net.impedance.loc[net.impedance.in_service]
    bus = net.bus.index
    a = bus.get_indexer(np.r_[line.from_bus, trafo.hv_bus, impedance.from_bus])
    b = bus.get_indexer(np.r_[line.to_bus, trafo.lv_bus, impedance.to_bus])
    if (a < 0).any() or (b < 0).any():
        raise ValueError("Source branch endpoint does not exist in the source case.")
    x = np.zeros((len(bus), len(BUS_FEATURES)))
    x[:, 0] = net.bus.vn_kv
    np.add.at(x[:, 1], np.r_[a, b], 1.0)
    for frame, column, source in ((net.load, 2, "p_mw"), (net.load, 3, "q_mvar"),
                                  (net.gen, 4, "p_mw"), (net.sgen, 4, "p_mw"),
                                  (net.sgen, 5, "q_mvar")):
        active = frame.loc[frame.in_service]
        np.add.at(x[:, column], bus.get_indexer(active.bus), active[source] * active.scaling)
    for table in (net.gen, net.ext_grid):
        active = table.loc[table.in_service]
        nodes = bus.get_indexer(active.bus)
        x[nodes, 6], x[nodes, 7] = 1, active.vm_pu
    x[bus.get_indexer(net.ext_grid.loc[net.ext_grid.in_service, "bus"]), 8] = 1
    x[:, 9], x[:, 10] = post, scale
    edges = torch.tensor(np.array([np.r_[a, b], np.r_[b, a]]), dtype=torch.long)
    return x, edges, a, b


def _rated_thermal(net: Any, x: np.ndarray, a: np.ndarray, b: np.ndarray, case: str) -> tuple[Data, np.ndarray]:
    """Use both-terminal MVA against verified continuous branch ratings in intact cases."""
    line = net.line.loc[net.line.in_service]
    trafo = net.trafo.loc[net.trafo.in_service]
    impedance = net.impedance.loc[net.impedance.in_service]
    if case == "activsg2000":
        ratings = np.r_[line.source_rate_a_mva, impedance.source_rate_a_mva]
    elif case == "case24_ieee_rts":
        line_rating = np.sqrt(3) * net.bus.loc[line.from_bus, "vn_kv"].to_numpy() * line.max_i_ka * line.parallel * line.df
        ratings = np.r_[line_rating, trafo.sn_mva * trafo.parallel * trafo.df]
        if not (np.allclose(np.unique(np.round(line_rating, 6)), [175, 500]) and
                np.allclose(trafo.sn_mva * trafo.parallel * trafo.df, 400)):
            raise ValueError("RTS-24 normal ratings differ from the verified MATPOWER source.")
    else:
        raise ValueError("Case requires verified normal ratings before thermal screening.")
    flow = []
    for res, sides in ((net.res_line.loc[line.index], ("from", "to")),
                       (net.res_trafo.loc[trafo.index], ("hv", "lv")),
                       (net.res_impedance.loc[impedance.index], ("from", "to"))):
        ends = [np.hypot(res[f"p_{side}_mw"], res[f"q_{side}_mvar"]) for side in sides]
        flow.extend(np.maximum(*ends))
    loading = 100 * np.asarray(flow) / ratings
    if not np.isfinite(loading).all():
        raise ValueError("Missing branch-terminal flow.")
    incident: dict[int, set[int]] = {}
    for i, (left, right) in enumerate(zip(a, b)):
        incident.setdefault(left, set()).add(i)
        incident.setdefault(right, set()).add(i)
    pairs = sorted({(i, j) for group in incident.values() for i in group for j in group if i != j})
    kind = np.r_[np.zeros(len(line)), np.ones(len(trafo) + len(impedance))]
    names = [f"{end}_{name}" for end in ("from", "to") for name in BUS_FEATURES]
    keys = [f"line:{i}" for i in line.index] + [f"trafo:{i}" for i in trafo.index] + [f"impedance:{i}" for i in impedance.index]
    kind_name = "is_cross_voltage_impedance" if case == "activsg2000" else "is_transformer"
    graph = Data(x=torch.tensor(np.column_stack([x[a], x[b], ratings, kind]), dtype=torch.float32),
                 edge_index=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).t().contiguous(),
                 y=torch.tensor(loading > 100 + 1e-8, dtype=torch.long), class_count=2,
                 feature_names=[*names, "continuous_rating_mva", kind_name], entity_ids=keys)
    return graph, loading


def intact_reference(base: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read the fixed, verified intact base solution and its pre-solve P/Q/P schedules."""
    return (base.res_bus.loc[base.bus.index, "vm_pu"].to_numpy(copy=True),
            _features(base, 1.0, False)[0][:, [2, 3, 4]].copy())


def run(case: str, groups: int, epochs: int, seed: int, profile: str = "base",
        source_case: Path | None = None, base_voltage_comparison: bool = False,
        model_output: Path | None = None) -> dict:
    """Generate public operating points and run grouped held-out evaluation by task."""
    import pandapower as pp
    import pandapower.networks as networks

    if case not in CASES or groups < 5 or epochs < 1 or seed < 0:
        raise ValueError("Specify a supported IEEE case, at least five groups, positive epochs and nonnegative seed.")
    if profile not in ("base", "redispatch") or (profile == "redispatch" and case != "case24_ieee_rts"):
        raise ValueError("The constrained redispatch profile is available only for RTS-24.")
    if (case == "activsg2000") != (source_case is not None):
        raise ValueError("Supply --source-case with the pinned 8.1 MATPOWER file only for activsg2000.")
    if base_voltage_comparison and case != "activsg2000":
        raise ValueError("The paired base-reference study is defined for ACTIVSg2000.")
    if model_output is not None and (not base_voltage_comparison or model_output.exists()):
        raise ValueError("--model-output requires --base-voltage-comparison and a new checkpoint file.")
    conversion = None
    if case == "activsg2000":
        case_file = source_case
        base, conversion = load_activs(case_file)
    else:
        base = getattr(networks, case)()
        case_file = Path(pp.pp_dir) / "networks" / "power_system_test_case_jsons" / f"{case}.json"
    digest = conversion["case_sha256"] if conversion else hashlib.sha256(case_file.read_bytes()).hexdigest()
    if base_voltage_comparison:
        # load_activs has already solved this fixed, source-schedule network.
        # Copy before any random sampling or line openings and reuse for every group.
        base_vm, base_schedule = intact_reference(base)
    graphs: dict[str, list[Data]] = {"voltage": [], "thermal": []}
    records = []
    for k in range(groups):
        if conversion is not None:
            scaled, scale, outage = sample_group(base, conversion, seed, k)
        else:
            rng = np.random.default_rng(np.random.SeedSequence([seed, k]))
            scaled = copy.deepcopy(base)
            if profile == "redispatch":
                scale = float(rng.uniform(0.90, 1.12))
                _rts_dispatch(scaled, scale, rng)
            else:
                scale = float(rng.uniform(0.70, 1.20))
                _schedule(scaled, scale, rng)
            outage = int(rng.choice(scaled.line.index[scaled.line.in_service]))
        group = f"{case}-{k}"
        for post in (False, True):
            net = copy.deepcopy(scaled)
            if post:
                net.line.at[outage, "in_service"] = False
            scenario = f"{group}-{'line-open' if post else 'intact'}"
            record = {"id": scenario, "group": group, "scale": scale, "opened_line": outage if post else None}
            records.append(record)
            x, edges, a, b = _features(net, scale, post)
            try:
                pp.runpp(net, **SOLVER)
            except pp.LoadflowNotConverged as exc:
                record.update(status="nonconverged", diagnostic=str(exc))
                continue
            vm = net.res_bus.loc[net.bus.index, "vm_pu"].to_numpy()
            if not net.converged or not np.isfinite(vm).all() or (vm <= 0).any():
                record.update(status="incomplete_voltage_solution", invalid_bus_count=int((~np.isfinite(vm) | (vm <= 0)).sum()))
                continue
            if profile == "redispatch" or conversion is not None:
                row = net.res_ext_grid.iloc[0]
                ref = net.ext_grid.iloc[0]
                record.update(slack_mw=float(row.p_mw), slack_mvar=float(row.q_mvar))
                if not (ref.min_p_mw - 1e-6 <= row.p_mw <= ref.max_p_mw + 1e-6
                        and ref.min_q_mvar - 1e-6 <= row.q_mvar <= ref.max_q_mvar + 1e-6):
                    record["status"] = "outside_slack_capability"
                    continue
            flags, mask = voltage_screen(vm, x[:, 0], post)
            graph = Data(x=torch.tensor(x, dtype=torch.float32), edge_index=edges,
                         y=torch.tensor(flags, dtype=torch.long), monitor_mask=torch.from_numpy(mask),
                         class_count=2, feature_names=BUS_FEATURES, entity_ids=[f"bus:{i}" for i in net.bus.index])
            if base_voltage_comparison:
                graph.reference_context = torch.tensor(reference_features(base_vm, base_schedule, x[:, [2, 3, 4]], post),
                                                       dtype=torch.float32)
                graph.reference_alarm = torch.from_numpy(voltage_screen(base_vm, x[:, 0], post)[0])
            solved = {"voltage": graph}
            record.update(status="solved", eligible_buses=int(mask.sum()),
                          voltage_flags=int(flags[mask].sum()), monitored_vm_min=float(vm[mask].min()),
                          monitored_vm_max=float(vm[mask].max()))
            if case in ("case24_ieee_rts", "activsg2000") and not post and not base_voltage_comparison:
                solved["thermal"], loading = _rated_thermal(net, x, a, b, case)
                record.update(monitored_branches=len(loading), thermal_flags=int(solved["thermal"].y.sum()),
                              max_loading_percent=float(loading.max()))
            for mode, g in solved.items():
                g.scenario_id, g.split_group_id = scenario, group
                g.baseline_entity_scope, g.baseline_entity_keys = digest, g.entity_ids
                g.baseline_entity_kind = "case-specific bus or typed branch"
                g.source_hashes = {case_file.name: digest}
                g.source_note = "Simulated public IEEE case; metrics conditional on solved, fully supplied scenarios."
                graphs[mode].append(g)
    metadata = {
        "executed_at": datetime.now(timezone.utc).isoformat(), "case": case, "case_sha256": digest,
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        (Path(__file__), Path(__file__).with_name("gnn_clean.py"))},
        "versions": {"pandapower": pp.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "solver": SOLVER, "seed": seed, "profile": profile, "requested_operating_groups": groups,
        "sampling": "PCG64([seed, group]); demand and scheduled P multiplier U[0.70,1.20], load-specific U[0.95,1.05] applied to P and Q, scheduled P clipped to supplied generator limits. Source voltage setpoints and shunts fixed; slack balances.",
        "topology": "Each group contains intact and one uniformly sampled source line opened; original line and transformer circuits otherwise retained. No remedial actions or dynamic faults.",
        "study_limits": "Conditional steady-state engineering comparison; no slack feasibility guarantee, time-domain, TSP exceptions, post-transient margin, or contingency completeness.",
        "scope": {"nominal_kv_min_exclusive": 100.0, "intact_voltage_pu": [0.95, 1.05],
                  "post_line_open_voltage_pu": [0.90, 1.05], "voltage_tolerance_pu": 1e-8, "source": GUIDE,
                  "thermal": "RTS-24 intact only, maximum terminal MVA > verified MATPOWER rateA (tolerance 1e-8 percentage point). No emergency ratings used; 118/300 placeholder ratings excluded."},
        "inventory": {name: len(base[name]) for name in ("bus", "line", "trafo", "impedance", "gen", "ext_grid", "sgen", "shunt", "load")},
        "scenarios": records, "evaluations": {},
    }
    if conversion is not None:
        metadata["conversion"] = conversion
        metadata["sampling"] = ("System demand U[0.90,1.10], site P/Q multiplier U[0.97,1.03]; original unit "
                                "commitment. Scheduled P changes apportioned to headroom in the source "
                                "min/max limits. Gross MW target uses the source generation/load ratio "
                                "and source slack schedule. Reject solved slack P/Q outside source bounds.")
        metadata["scope"]["thermal"] = "Intact only: larger terminal MVA > original positive MATPOWER rateA. Source rateB and rateC are zero."
        metadata["code_sha256"]["activs_source.py"] = hashlib.sha256(Path(__file__).with_name("activs_source.py").read_bytes()).hexdigest()
    if profile == "redispatch":
        metadata["sampling"] = ("PCG64([seed,group]); total MW U[0.90,1.12] times base, site multipliers "
                                "U[0.55,1.45] normalized to that total, P and Q multiplied together. "
                                "All non-slack gen and sgen P scheduled from lower bounds to upper bounds "
                                "in random unit order. Assumed 2.5% losses and target slack between 25% and "
                                "75% of source P range. Reject actual slack P or Q outside source limits "
                                "(1e-6 MW/Mvar numerical tolerance).")
    if base_voltage_comparison:
        metadata["code_sha256"]["base_voltage_study.py"] = hashlib.sha256(Path(__file__).with_name("base_voltage_study.py").read_bytes()).hexdigest()
        metadata["reference_voltage_comparison"] = compare_voltage_context(graphs["voltage"], epochs, seed, model_output)
        metadata["scope"]["thermal"] = "Voltage-only paired model comparison; no thermal evaluation."
        return metadata
    for mode, dataset in graphs.items():
        if len({g.split_group_id for g in dataset}) >= 5:
            _, history = train_gnn_multi_graph(dataset, seed=seed, epochs=epochs, batch_size=8, model_type="auto")
            metadata["evaluations"][mode] = history.attrs["evaluation"]
        else:
            reason = "insufficient eligible operating groups"
            if mode == "thermal" and case in ("case118", "case300"):
                reason = "not assessed: placeholder continuous MVA ratings in source case"
            metadata["evaluations"][mode] = {"status": reason, "eligible_groups": len({g.split_group_id for g in dataset})}
    return metadata


def main() -> None:
    """Run and save one new JSON report per requested case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--groups", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=("base", "redispatch"), default="base")
    parser.add_argument("--source-case", type=Path, help="Pinned MATPOWER 8.1 public .m file for activsg2000")
    parser.add_argument("--base-voltage-comparison", action="store_true",
                        help="Compare original and prior intact-base voltage features on the same held-out ACTIVSg2000 groups")
    parser.add_argument("--model-output", type=Path, help="New numeric checkpoint for the selected prior-voltage model")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with new_output(args.report) as destination:
        report = run(args.case, args.groups, args.epochs, args.seed, args.profile, args.source_case,
                     args.base_voltage_comparison, args.model_output)
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.case}: {sum(s['status']=='solved' for s in report['scenarios'])}/{len(report['scenarios'])} solves accepted; {args.report}")


if __name__ == "__main__":
    main()
