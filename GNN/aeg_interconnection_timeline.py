"""Batched candidate voltage screening across hourly project inputs on synthetic ACTIVSg2000."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from pandapower.topology import unsupplied_buses

from .activs_model import TARGET, load_model
from .aeg_dispatch import dispatch_metadata, plan_dispatch
from .aeg_interconnection import Progress, demand_for_project
from .aeg_interconnection_io import validate_profile
from .aeg_interconnection_texas import checked_texas_base
from .aeg_workspace import Workspace
from .base_voltage_study import reference_features
from .demo_assets import screen_directory
from .gnn_device import checked_device, execution_device
from .ieee_benchmark import BUS_FEATURES, _features, intact_reference

_BATCH = 16


@torch.inference_mode()
def screen_voltage_timeline(ws: Workspace, *, bus_id: int, peak_mw: float, power_factor: float,
                            profile: list[dict], outages: list[str], device: str,
                            progress: Progress | None = None, dispatch: str = "fixed") -> dict:
    """Score all hours in small disjoint graph batches, without using project AC results as inputs."""
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    normalized = validate_profile(profile)
    project = demand_for_project(bus_id, peak_mw, power_factor, 1.)
    if peak_mw <= 0 or not ws.active(f"bus:{project.bus_id}"):
        raise ValueError("Select an active source bus and positive project MW.")
    if not isinstance(outages, (list, tuple)) or any(not isinstance(uid, str) for uid in outages):
        raise ValueError("Select a list of independent line outages.")
    if len(set(outages)) != len(outages):
        raise ValueError("Each selected line outage must be distinct.")
    backend = checked_device(device)
    states = (None, *outages)
    base = checked_texas_base(ws, states)
    planner = plan_dispatch(ws.case, ws.edits, ws.parameters, dispatch)
    model, contract = load_model(screen_directory("ieee") / "activsg2000-prior-voltage.gmodel")
    model.to(backend).eval()
    bus_row = base.bus.index.get_loc(bus_id)
    base_vm, base_pq = intact_reference(base)
    total_mw = float(base_pq[:, 0].sum())
    mw_col, q_col, gen_col, scale_col = (BUS_FEATURES.index(key) for key in
                                          ("load_mw", "load_mvar", "scheduled_gen_mw", "system_scale"))
    mask = base.bus.vn_kv.to_numpy() > max(TARGET["nominal_kv_exclusive_min"], ws.limits.min_kv_exclusive)
    if not mask.any():
        raise ValueError("No bus lies inside the checkpoint and study voltage monitoring scope.")
    monitored_ids = base.bus.index.to_numpy()[mask]
    pairs = [(r["background_factor"], r["project_fraction"]) for r in normalized]
    unique = list(dict.fromkeys(pairs))
    total = len(unique) * len(states)
    by_state = {}
    alert_sets = {}
    for state_index, outage in enumerate(states):
        post = outage is not None
        net = deepcopy(base) if post else base
        if post:
            net.line.at[int(ws._item(outage).pp_index), "in_service"] = False
            if len(unsupplied_buses(net, respect_switches=True)):
                raise ValueError(f"{outage} disconnects buses from the reference. Use the AC study to assess supply.")
        template, edge_index, _, _ = _features(net, 1., post)
        n_buses = len(template)
        # Offset the edges to keep each hour's graph disconnected from the other graphs in its batch.
        batch_edges = torch.cat([edge_index + batch * n_buses for batch in range(_BATCH)], dim=1).to(backend)
        per_state = {}
        for offset in range(0, len(unique), _BATCH):
            selected = unique[offset:offset + _BATCH]
            if progress:
                progress(state_index * len(unique) + offset, total, f"Screening {outage or 'intact network'}")
            features = []
            digests = []
            for background, fraction in selected:
                x = template.copy()
                x[:, [mw_col, q_col]] *= background
                x[bus_row, mw_col] += project.p_mw * fraction
                x[bus_row, q_col] += project.q_mvar * fraction
                if planner is not None:
                    schedule = planner.schedule(background, project.p_mw * fraction)
                    x[:, gen_col] = planner.bus_mw(schedule)
                    digests.append(planner.digest(schedule))
                else:
                    digests.append(None)
                x[:, scale_col] = x[:, mw_col].sum() / total_mw
                extra = reference_features(base_vm, base_pq, x[:, [mw_col, q_col, gen_col]], post)
                features.append(np.column_stack((x, extra)))
            tensor = torch.as_tensor(np.vstack(features), dtype=torch.float32, device=backend)
            edges = batch_edges[:, :len(selected) * edge_index.shape[1]]
            scores = model(tensor, edges).softmax(dim=1)[:, 1].reshape(len(selected), n_buses).cpu().numpy()[:, mask]
            if not np.isfinite(scores).all():
                raise ValueError("The transmission voltage GNN produced a nonfinite score.")
            for pair, score, digest in zip(selected, scores, digests, strict=True):
                highest = int(np.argmax(score))
                flagged = tuple(monitored_ids[score >= contract["validation_cutoff"]].tolist())
                group = alert_sets.setdefault(flagged, len(alert_sets))
                per_state[pair] = dict(alert_buses=len(flagged), alert_set=group, schedule_sha256=digest,
                                       highest_score=float(score[highest]), highest_score_bus_id=int(monitored_ids[highest]))
        by_state[outage] = per_state
    if progress:
        progress(total, total, "Voltage screening complete")
    rows = [dict(hour=r["hour"], outage=outage, requested_mw=project.p_mw * pair[1], **by_state[outage][pair])
            for r, pair in zip(normalized, pairs, strict=True) for outage in states]
    return dict(schema_version=1, rows=rows, alert_bus_sets=[list(ids) for ids in alert_sets],
                summary=dict(hours=len(normalized), network_states=len(states), scored_states=len(rows),
                             states_with_alerts=sum(r["alert_buses"] > 0 for r in rows),
                             model_graphs=total, device=device, elapsed_seconds=perf_counter() - start),
                metadata=dict(case_id=ws.case.case_id, source_sha256=ws.case.source_sha256, bus_id=project.bus_id,
                              **dispatch_metadata(dispatch),
                              peak_mw=project.p_mw, power_factor=power_factor, profile=normalized, outages=list(outages),
                              limits=asdict(ws.limits), checkpoint_target=TARGET, assessed_buses=int(mask.sum()),
                              checkpoint_sha256=contract["artifact_sha256"], cutoff=contract["validation_cutoff"],
                              runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                              torch_version=str(torch.__version__), runtime=execution_device(next(model.parameters()).device),
                              started_utc=started,
                              completed_utc=datetime.now(timezone.utc).isoformat(),
                              assessment="Candidate voltage alerts on the synthetic network. Scores use one solved "
                                         "intact prior and proposed schedules. Confirm hour, topology, supply and "
                                         "capability limits with AC before assessing deliverable MW."))
