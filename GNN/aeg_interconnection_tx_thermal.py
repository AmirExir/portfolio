"""Pointwise intact synthetic-Texas branch loading from the frozen terminal-residual GNN."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .activs_geography import DEMO_CASE
from .activs_residual_data import TERMINAL_COLUMNS, loading_percent, scheduled_inputs
from .activs_source import SOURCE_SHA256
from .activs_thermal_features import ThermalStudyCase
from .activs_thermal_residual import load_residual, predict_terminals
from .aeg_dispatch import TexasDispatch, dispatch_metadata
from .aeg_interconnection import demand_for_project
from .aeg_studies import DemandOverlay
from .gnn_comparison import compare_alerts
from .ieee_benchmark import _features
from .model_artifact import load_package


class _ProjectHour(ThermalStudyCase):
    """Build the original checkpoint inputs from a proposed load schedule instead of a random draw."""

    def __init__(self, demand: DemandOverlay, dispatch: str = "fixed") -> None:
        self.scenario = dispatch_metadata(dispatch)
        super().__init__(DEMO_CASE)
        self.demand = demand

    def scheduled(self, seed: int, index: int) -> tuple[Data, Any, np.ndarray, dict]:
        """Generate terminal, regional and DC inputs from the same pre-solve MW schedule."""
        # scheduled_inputs calls the same signature for randomized and explicit operating points.
        net = deepcopy(self.base)
        demand = self.demand
        loads = net.load
        loads[["p_mw", "q_mvar"]] *= demand.background_factor
        if demand.p_mw:
            # Preserve the exact device roster required by the DC factorization. Merging
            # two constant-PQ devices at the same bus preserves both complex injections.
            zip_fields = ["const_z_p_percent", "const_i_p_percent", "const_z_q_percent", "const_i_q_percent"]
            if not set(zip_fields).issubset(loads):
                raise ValueError("Texas thermal GNN could not verify the active and reactive constant-power load fractions.")
            fixed_pq = loads[zip_fields].eq(0.).all(axis=1)
            eligible = loads.index[loads.bus.eq(demand.bus_id) & loads.in_service & (loads.scaling > 0) & fixed_pq]
            if eligible.empty:
                raise ValueError("Texas thermal GNN needs an existing active constant-PQ load at the project bus.")
            idx = eligible[0]
            loads.loc[idx, ["p_mw", "q_mvar"]] += np.array([demand.p_mw, demand.q_mvar]) / loads.at[idx, "scaling"]
        scheduled_mw = float((loads.p_mw * loads.scaling)[loads.in_service].sum())
        base_mw = self.source["source_total_load_mw"]
        scale = scheduled_mw / base_mw
        pos, ext = self.units["members"]["ext_grid"]
        record = dict(system_load_scale=scale, demand_mw=scheduled_mw, **self.scenario)
        if self.scenario["dispatch"] == "headroom":
            planner = TexasDispatch(self.base, self.units)
            schedule = planner.schedule(demand.background_factor, demand.p_mw)
            planner.apply(net, schedule)
            record["schedule_sha256"] = planner.digest(schedule)
        else:
            # With fixed non-reference MW, estimate the reference using unchanged base losses.
            schedule = self.units["base_p"].copy()
            schedule[pos] += scheduled_mw - base_mw
        record["estimated_reference_mw"] = float(schedule[pos].item())
        x, _, _, _ = _features(net, scale, False)
        x[net.bus.index.get_indexer(net.ext_grid.loc[ext, "bus"]), 4] += schedule[pos]
        baseline = self.physics.predict(net)
        branch_features = np.column_stack([x[self.a], x[self.b], self.static, self.base_loading, baseline])
        graph = Data(x=torch.tensor(branch_features, dtype=torch.float32), edge_index=self.edges,
                     physics_loading=torch.from_numpy(baseline))
        return graph, net, schedule, record


def _aligned_actual(rows: pd.DataFrame, reference: dict) -> pd.Series:
    """Require every original branch, orientation, continuous rating and physical loading exactly once."""
    source = rows.matpower_branch_row_1based.to_numpy(dtype=int)
    actual = pd.DataFrame(reference["branches"]).set_index("source_row", verify_integrity=True)
    if set(actual.index) != set(source):
        raise ValueError("The AC reference must include all intact source branch rows.")
    actual = actual.loc[source]
    expected_ids = [f"branch:{row}" for row in source]
    if (actual.branch_id.tolist() != expected_ids or not actual.in_service.all()
            or not actual.connection_status.eq("Connected").all()
            or not actual.rating_type.eq("continuous").all() or not actual.rating_basis.eq("mva").all()
            or not np.array_equal(actual.from_bus, rows.source_from_bus)
            or not np.array_equal(actual.to_bus, rows.source_to_bus)
            or not np.array_equal(actual.rating_mva, rows.source_rate_a_mva)
            or not np.isfinite(actual.loading_percent.to_numpy(dtype=float)).all()):
        raise ValueError("The AC reference has different terminal identities, ratings, or coverage from the checkpoint.")
    ac_loading = loading_percent(actual[list(TERMINAL_COLUMNS)].to_numpy(dtype=float),
                                 actual.rating_mva.to_numpy(dtype=float))
    if not np.allclose(ac_loading, actual.loading_percent, rtol=1e-10, atol=1e-10):
        raise ValueError("AC terminal powers disagree with their reported continuous MVA loading.")
    return pd.Series(ac_loading, index=expected_ids)


def texas_thermal_comparison(inputs: dict, hour: int, device: str, reference: dict) -> dict:
    """Compare the largest predicted terminal MVA against matched, full-coverage AC for one project hour."""
    if type(hour) is not int or not 1 <= hour <= len(inputs["profile"]):
        raise ValueError("Select an hour from the interconnection study.")
    row = inputs["profile"][hour - 1]
    demand = demand_for_project(inputs["bus_id"], inputs["peak_mw"] * row["project_fraction"],
                                inputs["power_factor"], row["background_factor"])
    dispatch = inputs.get("dispatch", "fixed")
    if (reference["source_sha256"] != SOURCE_SHA256 or reference["outage"] is not None
            or reference["status"] != "converged" or reference["edits"] or reference["parameters"]
            or reference.get("dispatch", "fixed") != dispatch
            or reference.get("demand_overlay") != asdict(demand) or reference["source_limit_violations"]):
        raise ValueError("Texas thermal GNN requires an intact, converged and source-capability-verified "
                         "ACTIVSg2000 AC reference matching the proposed hour and dispatch.")
    study = _ProjectHour(demand, dispatch)
    rows = study.branches()
    actual = _aligned_actual(rows, reference)
    # The explicit adapter supplies the selected hour's inputs. Neither argument samples a dispatch.
    x, prior, _, _, schedule = scheduled_inputs(study, 0, hour - 1)
    if dispatch == "headroom":
        summary = reference.get("dispatch_summary")
        if not isinstance(summary, dict) or summary.get("schedule_sha256") != schedule["schedule_sha256"]:
            raise ValueError("The AC reference and thermal GNN require the same generator dispatch schedule.")
    checkpoint = DEMO_CASE.parent / "thermal" / "activsg2000-thermal-residual.gmodel"
    payload = load_package(checkpoint)
    model, contract = load_residual(payload, device=device)
    ratings = rows.source_rate_a_mva.to_numpy()
    pq = predict_terminals(model, x, study.edges, prior, ratings,
                           branch_rows=rows.matpower_branch_row_1based.to_numpy(dtype=int))
    forecast = pd.Series(loading_percent(pq, ratings), index=actual.index)
    baseline = loading_percent(prior, ratings)
    limit = reference["limits"]["thermal_percent"]
    cutoff = limit + contract["target"]["tolerance_percentage_points"]
    predicted_flags, actual_flags = forecast > cutoff, actual > cutoff
    counts = compare_alerts(predicted_flags, actual_flags)
    positives = counts.detected + counts.missed
    alerts = counts.detected + counts.false_alerts
    error = (forecast - actual).abs()
    worst = error.idxmax()
    policy = "MW shared by available headroom" if dispatch == "headroom" else "fixed non-reference generation"
    return dict(unit="% of continuous MVA rating", mae_unit="percentage points", mae=float(error.mean()),
                physics_prior_mae=float(np.abs(baseline - actual.to_numpy()).mean()),
                max_absolute_error=float(error.at[worst]), max_error_branch_id=worst,
                assessed=len(actual), **asdict(counts), violation_f1=counts.violation_f1,
                precision=counts.detected / alerts if alerts else None, recall=counts.detected / positives if positives else None,
                cutoff_percent=limit, checkpoint_sha256=sha256(payload).hexdigest(), architecture=contract["architecture"],
                input_adapter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), scheduled_inputs=schedule,
                detected_branch_ids=actual.index[actual_flags & predicted_flags].tolist(),
                missed_branch_ids=actual.index[actual_flags & ~predicted_flags].tolist(),
                false_alert_branch_ids=actual.index[predicted_flags & ~actual_flags].tolist(),
                operating_point=f"Localized project demand with {policy} differs from the randomized "
                                "redispatch used in training. The physical loading threshold applies to "
                                "both AC and the estimate. Statistics describe this hour only.")
