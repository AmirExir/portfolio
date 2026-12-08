"""Case-specific GNN inference for AEGLab's editable public feeder models."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .aeg_parameters import apply_parameters
from .aeg_studies import DemandOverlay, solve_case
from .aeg_workspace import Workspace
from .demo_assets import screen_directory
from .gnn_device import available_devices, checked_device, execution_device
from .public_feeder import PublicFeeder, input_graphs, load_public_feeder
from .residual_screen import device_prediction, load_screen

CASES = ("mv_oberrhein", "cigre_mv")
TARGETS = {"voltage": "Bus voltage", "thermal": "Branch thermal loading"}


@dataclass
class WorkingScreen:
    """Aligned GNN and AC values with an auditable input, model and runtime identity."""

    rows: pd.DataFrame
    metadata: dict
    ac_report: dict | None


def checkpoint_path(case_id: str, target: str) -> Path:
    """Resolve only a known case and target through the configured feeder model directory."""
    if case_id not in CASES or target not in TARGETS:
        raise ValueError("Choose a supported public feeder and a voltage or thermal checkpoint.")
    return screen_directory("feeder") / f"{case_id}-{target}.gmodel"


def compatibility(ws: Workspace) -> str | None:
    """Explain a model-domain mismatch before AEGLab offers inference."""
    if ws.case.case_id not in CASES:
        return f"{ws.case.name} has no working-case GNN checkpoint in this panel."
    inventory = ws.case.equipment.set_index("equipment_id")
    for uid in ws.edits.keys() | ws.parameters.keys():
        if uid not in inventory.index or inventory.at[uid, "pp_table"] not in ("load", "sgen"):
            return f"The fixed-topology checkpoint cannot represent the working change to {uid}. Use AC power flow for this state."
    return None


def working_id(ws: Workspace) -> str:
    """Fingerprint original input, dispatch and switching overlays, and the assessment criteria."""
    inputs = dict(case=ws.case.case_id, source=ws.case.source_sha256, service=ws.edits,
                  setpoints=ws.parameters, criteria=asdict(ws.limits))
    if ws.names:
        inputs["working_names"] = ws.names
    return sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=len(CASES))
def _source(case_id: str) -> PublicFeeder:
    return load_public_feeder(case_id)


def _working_feeder(ws: Workspace) -> PublicFeeder:
    source = _source(ws.case.case_id)
    if source.source_hash != ws.case.source_sha256:
        raise ValueError("The active source fingerprint differs from the public model input.")
    # Qualify the actual source inputs as well as the source-file hash. A case built
    # from a different factory configuration could point to the same source file.
    for table, original in source.net.items():
        if isinstance(original, pd.DataFrame) and not table.startswith(("_", "res_")):
            if table not in ws.case.net or not original.equals(ws.case.net[table]):
                raise ValueError(f"The active source {table} table differs from the model's fixed feeder configuration.")
    net = deepcopy(ws.case.net)
    inventory = {row.equipment_id: row for row in ws.case.equipment.itertuples()}
    apply_parameters(net, inventory, ws.parameters)
    for uid, active in ws.edits.items():
        item = inventory[uid]
        if type(active) is not bool:
            raise ValueError(f"Invalid service state for {uid}.")
        net[item.pp_table].at[int(item.pp_index), "in_service"] = active
    for kind in ("load", "sgen"):
        if (net[kind].loc[net[kind].in_service, "p_mw"] < 0).any():
            raise ValueError("The feeder checkpoints require nonnegative active device MW. Use AC power flow for signed MW.")
    return replace(source, net=net)


def screen_working_case(ws: Workspace, target: str, device: str, *, verify_ac: bool = True,
                        demand: DemandOverlay | None = None) -> WorkingScreen:
    """Predict one physical quantity for the exact working dispatch and optionally solve it."""
    mismatch = compatibility(ws)
    if mismatch:
        raise ValueError(mismatch)
    backend = checked_device(device)
    path = checkpoint_path(ws.case.case_id, target)
    fitted, meta = load_screen(path)
    if (meta["case"], meta["mode"], meta["source_case_sha256"]) != (ws.case.case_id, target, ws.case.source_sha256):
        raise ValueError("The selected checkpoint does not match the active source, target and case fingerprint.")
    feeder = _working_feeder(ws)
    scenario = working_id(ws)
    if demand is not None:
        demand.apply(feeder.net, {row.equipment_id: row for row in ws.case.equipment.itertuples()})
        scenario = sha256(json.dumps([scenario, asdict(demand)], sort_keys=True).encode()).hexdigest()
    graph = input_graphs(feeder, scenario)[target]
    started = perf_counter()
    prediction = device_prediction(fitted, graph, backend)
    inference_ms = 1000 * (perf_counter() - started)
    estimate = graph.physics_estimate.numpy()
    if not np.isfinite(prediction).all():
        raise ValueError("The feeder model produced a nonfinite physical prediction.")
    rows = pd.DataFrame({"equipment_id": graph.entity_ids, "radial_estimate": estimate,
                         "gnn_estimate": prediction})
    limits = ws.limits
    if target == "voltage":
        kv = ws.case.buses.set_index("equipment_id").nominal_kv.loc[rows.equipment_id].to_numpy()
        monitored = kv > limits.min_kv_exclusive
        flag = (prediction < limits.low_pu - 1e-8) | (prediction > limits.high_pu + 1e-8)
    else:
        monitored = np.ones(len(rows), dtype=bool)
        flag = prediction > limits.thermal_percent + 1e-8
    rows["monitored"] = monitored
    rows["outside_physical_range"] = prediction <= 0 if target == "voltage" else prediction < 0
    rows["gnn_violation"] = pd.array(flag, dtype="boolean")
    rows.loc[~monitored, "gnn_violation"] = pd.NA
    ac_started = perf_counter()
    report = solve_case(ws.case, ws.edits, parameters=ws.parameters, limits=limits,
                        include_device_readings=True, demand=demand) if verify_ac else None
    ac_ms = 1000 * (perf_counter() - ac_started) if report is not None else None
    if report is not None:
        ws.label_report(report)
    if report is not None and report["status"] == "converged":
        collection, value, status = (("buses", "vm_pu", "voltage_status") if target == "voltage"
                                     else ("branches", "loading_percent", "thermal_status"))
        reference = pd.DataFrame(report[collection]).set_index("equipment_id", verify_integrity=True)
        reference = reference.loc[rows.equipment_id]
        rows["ac_value"] = reference[value].to_numpy(dtype=float)
        if not np.isfinite(rows.ac_value).all():
            raise ValueError("The AC reference is incomplete for the checkpoint's equipment IDs.")
        rows["ac_violation"] = pd.array(reference[status].isin(["Low", "High", "Overloaded"]), dtype="boolean")
        rows.loc[~monitored, "ac_violation"] = pd.NA
        rows["gnn_minus_ac"] = prediction - rows.ac_value
    runtime = execution_device(next(fitted.model.parameters()).device)
    metadata = {"case": ws.case.name, "case_id": ws.case.case_id, "source_sha256": ws.case.source_sha256,
                "working_case_sha256": scenario, "model_sha256": meta["artifact_sha256"], "checkpoint": path.name,
                "architecture": meta["architecture"], "target": target, "unit": "pu" if target == "voltage" else "%",
                "gnn_device": runtime["device"], "torch_version": runtime["torch_version"], "runtime": runtime,
                "graph_inference_ms": inference_ms,
                "ac_verification_ms": ac_ms,
                "run_at_utc": datetime.now(timezone.utc).isoformat(), "criteria": asdict(limits),
                "code_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ("aeg_gnn.py", "radial_features.py", "public_feeder.py", "residual_screen.py")},
                "service_edits": ws.edits.copy(), "setpoint_edits": deepcopy(ws.parameters), "working_names": ws.names.copy(),
                "ac_status": report["status"] if report else "not_requested",
                "ac_solver": report["solver"] if report else None,
                "operating_point": "working dispatch on the fixed public feeder; training calibration coverage unverified"}
    if demand is not None:
        metadata["demand_overlay"] = asdict(demand)
        metadata["operating_point"] = "intact feeder with hourly background scaling and an additive constant-PQ project"
    return WorkingScreen(rows, metadata, report)
