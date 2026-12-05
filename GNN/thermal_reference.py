"""Intact ACTIVSg2000 thermal reference using DC changes around a solved AC base.

Branch orientation follows pandapower's line, then impedance, from/to terminals.
One factorization represents the fixed positive series reactances with unity taps.
Each schedule changes active transfer. The external grid balances active-power
mismatch at the reference bus. Branch active losses and terminal Mvar retain
their fixed AC-base values. Reactive schedules, voltage changes and PV/PQ limit
transitions therefore require an AC solution to assess. Ratings are source
continuous Rate A in MVA, with both terminals evaluated independently.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


_BRANCH_FIELDS = ["from_bus", "to_bus", "in_service", "source_branch_row", "source_rate_a_mva"]
_FIXED = {
    "bus": ["vn_kv", "in_service"],
    "line": [*_BRANCH_FIELDS, "r_ohm_per_km", "x_ohm_per_km", "length_km", "parallel",
             "c_nf_per_km", "g_us_per_km"],
    "impedance": [*_BRANCH_FIELDS, "rft_pu", "rtf_pu", "xft_pu", "xtf_pu",
                  "sn_mva", "gf_pu", "bf_pu", "gt_pu", "bt_pu"],
    "ext_grid": ["bus", "in_service", "vm_pu", "va_degree"],
    "gen": ["bus", "in_service", "slack", "vm_pu"],
    "sgen": ["bus", "in_service"],
    "load": ["bus", "in_service"],
    "shunt": ["bus", "in_service", "q_mvar", "p_mw", "step", "vn_kv"],
}
_UNSUPPORTED = ("switch", "trafo", "trafo3w", "dcline", "ward", "xward", "storage",
                "asymmetric_load", "asymmetric_sgen", "svc", "ssc", "tcsc", "vsc",
                "bus_dc", "line_dc", "motor", "controller")


def _fixed_frame(net: Any, kind: str) -> pd.DataFrame:
    frame = net[kind]
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate {kind} IDs.")
    if frame.empty:
        return frame.iloc[:, :0]
    missing = set(_FIXED[kind]).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing fixed {kind} properties: {sorted(missing)}")
    return frame.loc[:, _FIXED[kind]]


def _check_supported(net: Any) -> None:
    for name in _UNSUPPORTED:
        if name in net and len(net[name]):
            raise ValueError(f"Unsupported {name} in the intact DC thermal reference.")


def _scheduled_injection_mw(net: Any) -> np.ndarray:
    """Aggregate pre-solve constant-power MW, positive into the network."""
    result = np.zeros(len(net.bus))
    for kind, sign in (("load", -1), ("gen", 1), ("sgen", 1)):
        table = net[kind].loc[net[kind].in_service]
        rows = net.bus.index.get_indexer(table.bus)
        mw = (table.p_mw * table.scaling).to_numpy(dtype=float)
        if (rows < 0).any() or not np.isfinite(mw).all():
            raise ValueError(f"Invalid {kind} schedule or missing bus.")
        np.add.at(result, rows, sign * mw)
    return result


class DCThermalReference:
    """Fixed-network, train-free both-terminal MVA comparator for schedule changes."""

    @classmethod
    def from_solved_base(cls, base: Any) -> DCThermalReference:
        """Capture one solved AC reference, source ordering, ratings and reduced DC matrix."""
        return cls(base)

    def __init__(self, base: Any) -> None:
        _check_supported(base)
        if (not base.converged or not base.get("_options", {}).get("ac") or
                not base.bus.in_service.all() or len(base.bus) < 2):
            raise ValueError("An intact, converged multi-bus AC reference is required.")
        vm = base.res_bus.loc[base.bus.index, "vm_pu"].to_numpy()
        if not np.isfinite(vm).all() or (vm <= 0).any():
            raise ValueError("Invalid base-solution bus voltages.")
        if len(base.ext_grid) != 1 or not base.ext_grid.in_service.all() or base.gen.slack.any():
            raise ValueError("The reference requires one external slack bus.")
        if not base.line.in_service.all() or not base.impedance.in_service.all():
            raise ValueError("Open branches fall outside the intact reference.")
        self._base_mva = float(base.sn_mva)
        self._frequency = float(base.f_hz)
        if not np.isfinite(self._base_mva) or self._base_mva <= 0:
            raise ValueError("Invalid system base MVA.")
        self._fixed = {kind: _fixed_frame(base, kind).copy() for kind in _FIXED}
        self._injection_mw = _scheduled_injection_mw(base)
        slack = base.bus.index.get_indexer(base.ext_grid.bus)[0]
        if slack < 0:
            raise ValueError("External grid references an unknown bus.")
        self._keep = np.arange(len(base.bus)) != slack
        branch_kinds = [kind for kind in ("line", "impedance") if len(base[kind])]
        if not branch_kinds:
            raise ValueError("At least one source-rated branch is required.")
        branches = pd.concat([base[kind] for kind in branch_kinds], ignore_index=True, sort=False)
        self.entity_ids = tuple(f"{kind}:{i}" for kind in branch_kinds for i in base[kind].index)
        source_rows = branches.source_branch_row.to_numpy(dtype=float)
        if not np.array_equal(np.sort(source_rows), np.arange(len(branches))):
            raise ValueError("Source branch rows must uniquely identify all source branches.")
        self._ratings = branches.source_rate_a_mva.to_numpy(dtype=float, copy=True)
        if not np.isfinite(self._ratings).all() or (self._ratings <= 0).any():
            raise ValueError("Every source Rate A must be positive finite MVA.")
        a = base.bus.index.get_indexer(branches.from_bus)
        b = base.bus.index.get_indexer(branches.to_bus)
        if (a < 0).any() or (b < 0).any() or (a == b).any():
            raise ValueError("Branch endpoints must identify two distinct buses.")
        line = base.line
        impedance = base.impedance
        kv = base.bus.vn_kv.to_numpy(dtype=float)
        if not np.isfinite(kv).all() or (kv <= 0).any() or not np.array_equal(
                kv[a[:len(line)]], kv[b[:len(line)]]):
            raise ValueError("Invalid voltage bases or a cross-voltage line without an impedance conversion.")
        if ((line.parallel <= 0).any() or (line.length_km <= 0).any() or
                (impedance.sn_mva <= 0).any() or
                not np.array_equal(impedance.xtf_pu, impedance.xft_pu)):
            raise ValueError("Positive series bases and reciprocal impedance are required.")
        # Xpu = Xohm / (kV^2 / system MVA). Impedance elements carry their own MVA base.
        line_x = ((line.x_ohm_per_km * line.length_km / line.parallel).to_numpy()
                  * self._base_mva / kv[a[:len(line)]] ** 2)
        imp_x = (impedance.xft_pu / impedance.sn_mva * self._base_mva).to_numpy()
        x_pu = np.r_[line_x, imp_x]
        if not np.isfinite(x_pu).all() or (x_pu <= 0).any():
            raise ValueError("All series reactances must be positive and finite.")
        self._b_mw_per_rad = self._base_mva / x_pu
        row = np.arange(len(branches))
        incidence = coo_matrix((np.r_[np.ones(len(row)), -np.ones(len(row))],
                                (np.r_[row, row], np.r_[a, b])),
                               shape=(len(row), len(base.bus))).tocsr()
        self._incidence = incidence[:, self._keep]
        if connected_components(incidence.T @ incidence, directed=False, return_labels=False) != 1:
            raise ValueError("The intact source branches must connect all buses to the slack.")
        nodal_b = self._incidence.T @ self._incidence.multiply(self._b_mw_per_rad[:, None])
        self._factor = splu(nodal_b.tocsc())
        columns = ["p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"]
        self._pq_base = np.vstack([base["res_" + kind].loc[base[kind].index, columns].to_numpy()
                                   for kind in branch_kinds]).astype(float)
        if not np.isfinite(self._pq_base).all():
            raise ValueError("Missing terminal MW/Mvar in the intact AC reference.")

    def _loading_percent(self, delta_from_mw: np.ndarray | float) -> np.ndarray:
        pf, qf, pt, qt = self._pq_base.T
        mva = np.maximum(np.hypot(pf + delta_from_mw, qf), np.hypot(pt - delta_from_mw, qt))
        return 100 * mva / self._ratings

    @property
    def zero_change_loading_percent(self) -> np.ndarray:
        """Both-terminal source Rate A loading at the fixed AC reference."""
        return self._loading_percent(0.0)

    def predict(self, scheduled_net: Any, entity_ids: Sequence[str] | None = None) -> np.ndarray:
        """Predict loading (% of source Rate A) using the scheduled network's inputs only."""
        _check_supported(scheduled_net)
        if scheduled_net.sn_mva != self._base_mva or scheduled_net.f_hz != self._frequency:
            raise ValueError("Source system MVA or frequency changed.")
        if entity_ids is not None and tuple(entity_ids) != self.entity_ids:
            raise ValueError("Supplied branch entity IDs differ from the reference order.")
        for kind, reference in self._fixed.items():
            if not reference.equals(_fixed_frame(scheduled_net, kind)):
                raise ValueError(f"Fixed {kind} ordering, topology or equipment parameters changed.")
        change = _scheduled_injection_mw(scheduled_net) - self._injection_mw
        angles_rad = self._factor.solve(change[self._keep])
        delta_from_mw = self._b_mw_per_rad * (self._incidence @ angles_rad)
        loading = self._loading_percent(delta_from_mw)
        if not np.isfinite(loading).all():
            raise ValueError("Scheduled injection produced a nonfinite DC loading estimate.")
        return loading
