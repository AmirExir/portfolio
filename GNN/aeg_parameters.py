"""Validated working inputs for AEGLab's balanced positive-sequence equipment."""
from __future__ import annotations

from collections.abc import Mapping
from math import isfinite, sqrt
from numbers import Real
from typing import Any

import pandas as pd

# MW and Mvar inputs are nominal values before the source device's scaling factor.
PROPERTY_LABELS = {
    "p_mw": "Active power (MW)", "q_mvar": "Reactive power (Mvar)",
    "vm_pu": "Regulated voltage (pu)",
    "min_p_mw": "Minimum active power (MW)", "max_p_mw": "Maximum active power (MW)",
    "min_q_mvar": "Minimum reactive power (Mvar)", "max_q_mvar": "Maximum reactive power (Mvar)",
    "length_km": "Modeled length (km)", "r_ohm_per_km": "Series resistance (Ω/km)",
    "x_ohm_per_km": "Series reactance (Ω/km)", "c_nf_per_km": "Shunt capacitance (nF/km)",
    "series_r_pu": "Series resistance (pu on system MVA base)",
    "series_x_pu": "Series reactance (pu on system MVA base)",
    "vk_percent": "Short-circuit impedance (%)", "vkr_percent": "Resistive component (%)",
}
_BOUNDS = ("min_p_mw", "max_p_mw", "min_q_mvar", "max_q_mvar")
_FIELDS = {"load": ("p_mw", "q_mvar"), "sgen": ("p_mw", "q_mvar"), "shunt": ("p_mw", "q_mvar"),
           "gen": ("p_mw", "vm_pu"), "ext_grid": ("vm_pu",),
           "line": ("length_km", "r_ohm_per_km", "x_ohm_per_km", "c_nf_per_km"),
           "trafo": ("vk_percent", "vkr_percent")}


def load_q_from_pf(p_mw: float, power_factor: float, direction: str) -> float:
    """Compute signed nominal load Mvar from consuming MW and displacement PF magnitude."""
    if (isinstance(p_mw, bool) or not isinstance(p_mw, Real) or not isfinite(p_mw) or p_mw <= 0):
        raise ValueError("Power-factor entry requires positive load MW. Enter signed MW and Mvar directly for other loads.")
    if (isinstance(power_factor, bool) or not isinstance(power_factor, Real)
            or not isfinite(power_factor) or not 0 < power_factor <= 1):
        raise ValueError("Enter a finite power-factor magnitude greater than zero and at most one.")
    if direction not in ("leading", "lagging"):
        raise ValueError("Choose leading or lagging power factor for the load.")
    # sqrt((1-pf)(1+pf)) avoids precision loss near unity.
    q = p_mw * sqrt((1 - power_factor) * (1 + power_factor)) / power_factor
    if not isfinite(q):
        raise ValueError("This MW and power factor exceed the finite Mvar range.")
    return -q if direction == "leading" and q else q


def _enabled(row: pd.Series, field: str) -> bool:
    value = row.get(field)
    return pd.notna(value) and bool(value)


def source_properties(net: Any, item: Any) -> dict[str, float | None]:
    """Return source inputs with optional generator limits represented explicitly as unspecified."""
    table = item.pp_table
    if table == "impedance":
        row = net.impedance.loc[int(item.pp_index)]
        if (row.rft_pu != row.rtf_pu or row.xft_pu != row.xtf_pu or row.sn_mva <= 0
                or not all(isfinite(value) for value in (row.rft_pu, row.xft_pu, row.sn_mva))):
            return {}
        ratio = net.sn_mva / row.sn_mva
        return {"series_r_pu": float(row.rft_pu * ratio), "series_x_pu": float(row.xft_pu * ratio)}
    fields = _FIELDS.get(table, ())
    if not fields:
        return {}
    row = net[table].loc[int(item.pp_index)]
    # tabular impedances or shunts may supersede the constant input fields.
    if ((table == "trafo" and _enabled(row, "tap_dependency_table"))
            or (table == "shunt" and _enabled(row, "step_dependency_table"))):
        return {}
    if table == "gen" and bool(row.slack):
        fields = ("vm_pu",)
    result = {key: float(row[key]) for key in fields if pd.notna(row.get(key)) and isfinite(row[key])}
    if table in ("sgen", "gen", "ext_grid"):
        # A Q(P) curve is a different model from a pair of constant Q limits.
        bounds = _BOUNDS[:2] if _enabled(row, "reactive_capability_curve") else _BOUNDS
        for key in bounds:
            value = row.get(key)
            result[key] = float(value) if pd.notna(value) and isfinite(value) else None
    return result


def source_values(net: Any, item: Any) -> dict[str, float]:
    """Read independent dispatch/voltage inputs from the original operating-setpoint API."""
    if item.pp_table not in ("load", "gen", "sgen", "ext_grid"):
        return {}
    return {key: value for key, value in source_properties(net, item).items()
            if key in ("p_mw", "q_mvar", "vm_pu") and value is not None}


def validated_values(net: Any, item: Any, values: Mapping[str, float | None]) -> dict[str, float | None]:
    """Validate a partial edit against the complete device record and units of the AC solver."""
    source = source_properties(net, item)
    if not isinstance(values, Mapping) or not values or not values.keys() <= source.keys():
        raise ValueError(f"Unsupported setpoint for {item.equipment_id}. Editable fields: {', '.join(source) or 'none'}.")
    result = {}
    for key, value in values.items():
        if key in _BOUNDS and value is None:
            result[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{PROPERTY_LABELS[key]} must be a finite number.")
        if key in ("vm_pu", "length_km") and value <= 0:
            raise ValueError(f"{PROPERTY_LABELS[key]} must be positive.")
        result[key] = float(value)
    proposed = {**source, **result}
    for quantity in ("p_mw", "q_mvar"):
        low, high = f"min_{quantity}", f"max_{quantity}"
        if low in result or high in result:
            minimum, maximum = proposed[low], proposed[high]
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"{PROPERTY_LABELS[low]} exceeds {PROPERTY_LABELS[high]}.")
    if item.pp_table == "impedance" and proposed["series_r_pu"] == proposed["series_x_pu"] == 0:
        raise ValueError("A series impedance needs nonzero resistance or reactance.")
    if item.pp_table == "line" and proposed.get("r_ohm_per_km") == proposed.get("x_ohm_per_km") == 0:
        raise ValueError("A line needs nonzero series resistance or reactance.")
    if item.pp_table == "trafo" and (proposed["vk_percent"] <= 0
            or not 0 <= proposed["vkr_percent"] <= proposed["vk_percent"]):
        raise ValueError("Transformer impedance must be positive and at least its nonnegative resistive component.")
    return result


def parameter_overrides(net: Any, item: Any, values: Mapping[str, float | None]) -> dict[str, float | None]:
    """Keep validated values differing from the immutable source record."""
    original = source_properties(net, item)
    return {key: value for key, value in validated_values(net, item, values).items() if value != original[key]}


def apply_parameters(net: Any, inventory: dict, parameters: Mapping[str, Mapping[str, float | None]]) -> dict:
    """Apply working inputs to the solver's private copy and return the accepted record."""
    if not isinstance(parameters, Mapping):
        raise ValueError("Expected an equipment setpoint table.")
    accepted = {}
    for uid, values in parameters.items():
        if uid not in inventory:
            raise ValueError(f"Unknown setpoint equipment {uid!r}.")
        item = inventory[uid]
        accepted[uid] = validated_values(net, item, values)
        for key, value in accepted[uid].items():
            index = int(item.pp_index)
            if item.pp_table == "impedance":
                # The operator edits one reciprocal series element on the system base.
                axis = {"series_r_pu": "r", "series_x_pu": "x"}[key]
                on_device_base = value * net.impedance.at[index, "sn_mva"] / net.sn_mva
                net.impedance.loc[index, [axis + "ft_pu", axis + "tf_pu"]] = on_device_base
            else:
                net[item.pp_table].at[index, key] = float("nan") if value is None else value
    return accepted
