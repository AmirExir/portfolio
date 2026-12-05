"""Generate the historical IEEE-14 combined-alarm schema in a new directory.

Use python -m GNN.ieee_benchmark or python -m GNN.run_ac_study for the supported
solver-backed experiments with separate thermal and voltage targets.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .output_files import new_output
else:
    from output_files import new_output

LOG = logging.getLogger(__name__)


def sample_scenario(base_net: Any, rng: np.random.Generator, *, record: dict | None = None
                    ) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return legacy bus/edge frames or record a failed solve and return the historical None pair."""
    import pandapower as pp

    audit = {} if record is None else record
    net = deepcopy(base_net)
    for load in net.load.index:
        net.load.at[load, "p_mw"] *= rng.uniform(0.7, 1.3)
        net.load.at[load, "q_mvar"] *= rng.uniform(0.7, 1.3)
    outage = int(rng.choice(net.line.index)) if rng.random() < 0.5 else None
    if outage is not None:
        net.line.at[outage, "in_service"] = False
    audit["opened_line"] = outage
    try:
        pp.runpp(net, enforce_q_lims=True, init="results")
    except pp.LoadflowNotConverged as exc:
        audit.update(status="nonconverged", diagnostic=str(exc))
        LOG.warning("Rejected legacy scenario %s: %s", audit.get("scenario"), exc)
        return None, None

    vm = net.res_bus.vm_pu.reindex(net.bus.index)
    active = net.line.loc[net.line.in_service]
    loading = net.res_line.loading_percent.reindex(active.index)
    if not net.converged or not np.isfinite(vm).all() or (vm <= 0).any() or not np.isfinite(loading).all():
        audit.update(status="incomplete_solution", invalid_buses=int((~np.isfinite(vm) | (vm <= 0)).sum()),
                     invalid_active_lines=int((~np.isfinite(loading)).sum()))
        LOG.warning("Rejected legacy scenario with incomplete AC results: %s", audit)
        return None, None
    p_load = net.load.groupby("bus").p_mw.sum().reindex(net.bus.index, fill_value=0.0)
    voltage_alarm = (vm < 0.95) | (vm > 1.05)
    exceeded = active.loc[loading > 100]
    thermal_buses = set(exceeded.from_bus) | set(exceeded.to_bus)
    alarm = voltage_alarm.astype(int) + 2 * net.bus.index.isin(thermal_buses).astype(int)
    bus_frame = pd.DataFrame({"bus": net.bus.index, "voltage": vm.to_numpy(),
                              "load_MW": p_load.to_numpy(), "alarm_flag": alarm.to_numpy()})
    audit.update(status="solved", bus_rows=len(bus_frame), active_line_rows=len(active))
    return bus_frame, active[["from_bus", "to_bus"]].reset_index(drop=True)


def generate(output: Path, scenarios: int = 1000, seed: int = 0) -> dict:
    """Write the legacy files and scenario dispositions, refusing every existing destination."""
    if scenarios < 1 or seed < 0:
        raise ValueError("Use a positive scenario count and nonnegative seed.")
    if output.exists():
        raise FileExistsError(f"Legacy generator requires a new output directory: {output}")
    import pandapower as pp
    import pandapower.networks as pn

    base = pn.case14()
    case = Path(pp.pp_dir) / "networks" / "power_system_test_case_jsons" / "case14.json"
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    buses, edges, records = [], [], []
    for index in range(scenarios):
        record = {"scenario": index}
        bus, edge = sample_scenario(base, rng, record=record)
        records.append(record)
        if bus is not None and edge is not None:
            buses.append(bus.assign(scenario=index))
            edges.append(edge.assign(scenario=index))
    report = {
        "source_case": case.name, "source_sha256": hashlib.sha256(case.read_bytes()).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "executed_at": datetime.now(timezone.utc).isoformat(), "pandapower": pp.__version__,
        "seed": seed, "requested": scenarios, "accepted": len(buses),
        "scope": "Legacy IEEE-14 demonstration: independent per-load P/Q scaling uniform [0.7,1.3]; "
                 "50% chance of one line opening; no generator redispatch; Q limits enabled. "
                 "Bus alarm = voltage outside [0.95,1.05] pu + 2 times incident active-line loading "
                 "above 100% of imported loading rating. Transformer loading excluded. No verified "
                 "normal/emergency thermal criteria or ERCOT applicability.",
        "scenarios": records,
    }
    if buses:
        for name, frames in (("bus_scenarios.csv", buses), ("edge_scenarios.csv", edges)):
            with new_output(output / name) as destination:
                pd.concat(frames, ignore_index=True).to_csv(destination, index=False)
    with new_output(output / "legacy_run.json") as destination:
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Run a historical export without overwriting the project's bundled data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for legacy CSVs and run report")
    parser.add_argument("--scenarios", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        report = generate(args.output, args.scenarios, args.seed)
    except (FileExistsError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Accepted {report['accepted']} of {report['requested']} legacy scenarios. See {args.output / 'legacy_run.json'}.")
    if not report["accepted"]:
        parser.exit(1, "No fully solved scenarios. Check the per-scenario diagnostics.\n")


if __name__ == "__main__":
    main()
