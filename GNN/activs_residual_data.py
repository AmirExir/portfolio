"""Pre-solve inputs and source-aligned continuous AC targets for intact ACTIVSg2000."""
from __future__ import annotations

from typing import Any

import numpy as np

from .activs_thermal_features import FEATURES, THERMAL_TARGET, ThermalStudyCase
from .thermal_reference import _scheduled_injection_mw

TERMINAL_COLUMNS = ("p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar")
_CONTEXT = ("load_mw", "load_mvar", "scheduled_gen_mw")
FEATURE_NAMES = [
    *FEATURES, *(f"prior_{column}" for column in TERMINAL_COLUMNS),
    "dc_change_from_mw", "series_x_pu", "series_r_pu", "base_from_voltage_pu",
    "base_to_voltage_pu", "estimated_from_angle_deg", "estimated_to_angle_deg",
    *(f"{region}_{feature}" for region in ("from_zone", "to_zone", "system") for feature in _CONTEXT),
]


def loading_percent(terminals: np.ndarray, rating_mva: np.ndarray) -> np.ndarray:
    """Evaluate maximum terminal MVA as percent of the branch's positive source Rate A."""
    ends = np.asarray(terminals)
    ratings = np.asarray(rating_mva)
    if (ends.ndim < 2 or ends.shape[-1] != 4 or ratings.shape != (ends.shape[-2],)
            or not np.isfinite(ends).all() or not np.isfinite(ratings).all() or (ratings <= 0).any()):
        raise ValueError("Finite from/to MW and Mvar and one positive Rate A per branch are required.")
    return 100 * np.maximum(np.hypot(ends[..., 0], ends[..., 1]),
                            np.hypot(ends[..., 2], ends[..., 3])) / ratings


def scheduled_inputs(study: ThermalStudyCase, seed: int, index: int
                     ) -> tuple[np.ndarray, np.ndarray, Any, np.ndarray, dict]:
    """Build inputs from the fixed solved base and proposed schedules before scenario AC.

    Four-column power arrays always use the pandapower sign into each branch terminal.
    The extra DC angles add an incremental reduced-B solution to the base AC angles.
    Zonal and system inputs include the proposed reference-unit MW schedule.
    """
    graph, net, p, record = study.scheduled(seed, index)
    base, dc = study.base, study.physics
    # Reuse the pinned classifier's validated PTDF factorization and terminal ordering.
    # The sparse solve applies PTDFs without materializing a branch-by-bus matrix.
    injection = _scheduled_injection_mw(net) - dc._injection_mw
    angle_delta = np.zeros(len(base.bus))
    angle_delta[dc._keep] = dc._factor.solve(injection[dc._keep])
    delta_mw = dc._b_mw_per_rad * (dc._incidence @ angle_delta[dc._keep])
    prior = dc._pq_base.copy()
    prior[:, 0] += delta_mw
    prior[:, 2] -= delta_mw
    if not np.allclose(loading_percent(prior, dc._ratings), graph.physics_loading.numpy(),
                       rtol=1e-12, atol=1e-12):
        raise ValueError("Terminal approximation disagrees with the classifier's DC reference.")

    proposed = np.zeros((len(net.bus), len(_CONTEXT)))
    active_load = net.load.loc[net.load.in_service]
    load_indices = net.bus.index.get_indexer(active_load.bus)
    np.add.at(proposed[:, :2], load_indices,
              active_load[["p_mw", "q_mvar"]].to_numpy() * active_load.scaling.to_numpy()[:, None])
    for kind, (positions, rows) in study.units["members"].items():
        table = net[kind].loc[rows]
        effective = p[positions] if kind == "ext_grid" else p[positions] * table.scaling.to_numpy()
        np.add.at(proposed[:, 2], net.bus.index.get_indexer(table.bus), effective)
    _, zone = np.unique(net.bus.zone.to_numpy(), return_inverse=True)
    zonal = np.zeros((int(zone.max()) + 1, len(_CONTEXT)))
    np.add.at(zonal, zone, proposed)
    a, b = study.a, study.b
    base_voltage = base.res_bus.loc[base.bus.index]
    angles = base_voltage.va_degree.to_numpy() + np.rad2deg(angle_delta)
    line, impedance = base.line, base.impedance
    kv = base.bus.vn_kv.to_numpy()
    r_pu = np.r_[(line.r_ohm_per_km * line.length_km / line.parallel).to_numpy()
                 * base.sn_mva / kv[a[:len(line)]] ** 2,
                 (impedance.rft_pu * base.sn_mva / impedance.sn_mva).to_numpy()]
    x = np.column_stack((graph.x.numpy(), prior, delta_mw, dc._base_mva / dc._b_mw_per_rad,
                         r_pu, base_voltage.vm_pu.to_numpy()[a], base_voltage.vm_pu.to_numpy()[b],
                         angles[a], angles[b], zonal[zone[a]], zonal[zone[b]],
                         np.broadcast_to(proposed.sum(axis=0), (len(a), len(_CONTEXT))))).astype(np.float32)
    if x.shape != (len(a), len(FEATURE_NAMES)) or not np.isfinite(x).all():
        raise ValueError("Incomplete scheduled residual features.")
    return x, prior, net, p, record


def terminal_targets(study: ThermalStudyCase, net: Any, record: dict) -> np.ndarray:
    """Extract both terminals after an accepted balanced AC solve, checking event identities."""
    if record.get("status") != "accepted" or not net.converged:
        raise ValueError("Continuous labels require an accepted, independently solved scenario.")
    kinds = ("line", "impedance")
    ids = tuple(f"{kind}:{i}" for kind in kinds for i in net[kind].index)
    if ids != study.physics.entity_ids:
        raise ValueError("AC results and scheduled branch order differ.")
    result = np.vstack([net[f"res_{kind}"].loc[net[kind].index, list(TERMINAL_COLUMNS)].to_numpy()
                        for kind in kinds])
    loading = loading_percent(result, study.physics._ratings)
    flags = loading > THERMAL_TARGET["limit_percent"] + THERMAL_TARGET["tolerance_percentage_points"]
    if (np.flatnonzero(flags).tolist() != record["positive_branch_indices"]
            or not np.isclose(loading.max(), record["max_loading_percent"], rtol=1e-12, atol=1e-12)):
        raise ValueError("Terminal labels disagree with the balanced AC result's audited loading.")
    return result
