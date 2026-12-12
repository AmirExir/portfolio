"""Pre-solve generation schedules for the original synthetic Texas interconnection case."""
from __future__ import annotations

from hashlib import sha256
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .activs_geography import DEMO_CASE
from .activs_source import SOURCE_SHA256


def source_limit_message(violation: dict) -> str:
    """Describe one solved injection and its declared bound in the same physical units."""
    unit = "MW" if violation["quantity"] == "p_mw" else "Mvar"
    bound = "maximum" if violation["bound"].startswith("max_") else "minimum"
    actual, limit = violation["measured"], violation["limit"]
    return (f"{violation['equipment_id']} supplied {actual:.4f} {unit} against a {bound} of "
            f"{limit:.4f} {unit} (difference {abs(actual - limit):.4g} {unit}).")


def dispatch_assumption(dispatch: str) -> str:
    """Return the study assumption, rejecting unknown scenarios instead of defaulting to fixed."""
    if dispatch == "fixed":
        return "Non-reference MW schedules stay fixed. The reference balances demand and losses."
    if dispatch == "headroom":
        return ("Online non-reference generators share each MW change in proportion to available upward or "
                "downward range. Scheduled generation scales with total demand at the base generation/load "
                "ratio. The reference balances residual losses. Commitment and voltage setpoints stay fixed "
                "and the same schedule applies to each outage. No ramp, reserve or economic optimization.")
    raise ValueError("Choose fixed or headroom dispatch.")


class TexasDispatch:
    """Allocate hourly MW in online MATPOWER source order without using any project AC output."""

    def __init__(self, net: Any, units: dict | None = None) -> None:
        from .activs_thermal_probe import source_units

        self.units = units if units is not None else source_units(DEMO_CASE, net)
        self.base_p = self.units["base_p"]
        self.reference, _ = self.units["members"]["ext_grid"]
        if len(self.reference) != 1 or net.gen.slack.any():
            raise ValueError("Texas dispatch requires the original single reference generator.")
        self.bus_rows = np.full(len(self.base_p), -1, dtype=int)
        self.bus_count = len(net.bus)
        for kind, (positions, indices) in self.units["members"].items():
            table = net[kind]
            devices = table.loc[indices]
            if not devices.in_service.all() or table.in_service.sum() != len(indices):
                raise ValueError("Texas dispatch requires the original online commitment.")
            if kind != "ext_grid":
                if not devices.scaling.eq(1.).all() or not np.array_equal(devices.p_mw, self.base_p[positions]):
                    raise ValueError("Texas dispatch requires the original source MW setpoints and scaling.")
                self.bus_rows[positions] = net.bus.index.get_indexer(devices.bus)
        self.participants = self.bus_rows >= 0
        if self.participants.sum() != len(self.base_p) - 1:
            raise ValueError("An online Texas generator has no corresponding bus.")
        loads = net.load.loc[net.load.in_service]
        self.base_load = float((loads.p_mw * loads.scaling).to_numpy().sum())
        if not isfinite(self.base_load) or self.base_load <= 0:
            raise ValueError("Texas dispatch requires positive finite total source demand.")

    def schedule(self, background_factor: float, project_mw: float) -> np.ndarray:
        """Scale the base MW balance, keeping the reference target fixed before the AC solve."""
        from .activs_thermal_probe import allocate

        for value in (background_factor, project_mw):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError("Background factor and project MW must be finite and nonnegative.")
        delta = float(self.base_p.sum()) * (background_factor - 1. + project_mw / self.base_load)
        low, high = self.units["low"], self.units["high"]
        room = high - self.base_p if delta >= 0 else self.base_p - low
        room[self.reference] = 0.
        if not isfinite(delta) or abs(delta) > room.sum() + 1e-8:
            direction = "upward" if delta > 0 else "downward"
            raise ValueError(f"Insufficient {direction} generator headroom. Required {abs(delta):.3f} MW, "
                             f"available {room.sum():.3f} MW. Review the load profile or dispatch scenario.")
        return allocate(self.base_p, low, high, room, delta)

    def apply(self, net: Any, schedule: np.ndarray) -> None:
        """Apply a validated schedule to a private solver or feature copy only."""
        if (schedule.shape != self.base_p.shape or not np.isfinite(schedule).all()
                or (schedule < self.units["low"] - 1e-8).any() or (schedule > self.units["high"] + 1e-8).any()
                or not np.array_equal(schedule[self.reference], self.base_p[self.reference])):
            raise ValueError("The Texas MW schedule is incomplete, out of bounds or changes the reference target.")
        for kind in ("gen", "sgen"):
            positions, indices = self.units["members"][kind]
            net[kind].loc[indices, "p_mw"] = schedule[positions]

    def bus_mw(self, schedule: np.ndarray) -> np.ndarray:
        """Sum scheduled non-reference MW by bus as required by the voltage checkpoint."""
        return np.bincount(self.bus_rows[self.participants], weights=schedule[self.participants],
                           minlength=self.bus_count)

    @staticmethod
    def digest(schedule: np.ndarray) -> str:
        """Fingerprint proposed MW in online source order, including the fixed reference target."""
        return sha256(np.asarray(schedule, dtype="<f8").tobytes()).hexdigest()

    def summary(self, schedule: np.ndarray) -> dict:
        """Describe the planned MW changes separately from solved source injections."""
        return dict(schedule_sha256=self.digest(schedule), online_units=len(schedule),
                    changed_units=int(np.count_nonzero(schedule != self.base_p)),
                    change_mw=float((schedule - self.base_p).sum()),
                    scheduled_nonreference_mw=float(schedule[self.participants].sum()),
                    reference_target_mw=float(schedule[self.reference].item()))


def dispatch_metadata(dispatch: str) -> dict:
    """Identify the scenario and implementation needed to replay an exported schedule."""
    result = dict(dispatch=dispatch, dispatch_assumption=dispatch_assumption(dispatch))
    if dispatch == "headroom":
        result["dispatch_code_sha256"] = {
            name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("aeg_dispatch.py", "activs_thermal_probe.py")}
    return result


def check_schedule(dispatch: str, recorded: str | None, summary: dict | None) -> None:
    """Reject mismatched AC and GNN MW schedules, allowing historical fixed screens."""
    dispatch_assumption(dispatch)
    if dispatch == "fixed":
        if recorded is None and summary is None:
            return
    elif isinstance(recorded, str) and len(recorded) == 64 and summary and recorded == summary.get("schedule_sha256"):
        return
    raise ValueError("The recorded generator schedule differs from this dispatch. Screen the profile again.")


def plan_dispatch(case: Any, edits: dict, parameters: dict, dispatch: str) -> TexasDispatch | None:
    """Keep working edits and all other networks on the existing fixed-dispatch path."""
    dispatch_assumption(dispatch)
    if dispatch == "fixed":
        return None
    if case.case_id != "activsg2000" or case.source_sha256 != SOURCE_SHA256 or edits or parameters:
        raise ValueError("Sharing MW by headroom requires the original ACTIVSg2000 case without service or "
                         "parameter edits. Use fixed generation to study an edited case.")
    return TexasDispatch(case.net)
