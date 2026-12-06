"""Validated operating setpoints for the working positive-sequence case."""
from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import Any

# MW and Mvar are nominal values before the source device's scaling factor.
_FIELDS = {"load": ("p_mw", "q_mvar"), "sgen": ("p_mw", "q_mvar"),
           "gen": ("p_mw", "vm_pu"), "ext_grid": ("vm_pu",)}


def source_values(net: Any, item: Any) -> dict[str, float]:
    """Return finite source setpoints which the AC model uses as independent inputs."""
    table, index = item.pp_table, int(item.pp_index)
    fields = _FIELDS.get(table, ())
    if table == "gen" and bool(net.gen.at[index, "slack"]):
        fields = ("vm_pu",)
    return {key: float(net[table].at[index, key]) for key in fields
            if isfinite(net[table].at[index, key])}


def validated_values(net: Any, item: Any, values: Mapping[str, float]) -> dict[str, float]:
    """Accept an atomic partial update, preserving signed P/Q and positive voltage units."""
    source = source_values(net, item)
    if not isinstance(values, Mapping) or not values or not values.keys() <= source.keys():
        raise ValueError(f"Unsupported setpoint for {item.equipment_id}. Editable fields: {', '.join(source) or 'none'}.")
    result = {}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{key} must be a finite number.")
        if key == "vm_pu" and value <= 0:
            raise ValueError("The regulated voltage must be positive in per unit.")
        result[key] = float(value)
    return result


def parameter_overrides(net: Any, item: Any, values: Mapping[str, float]) -> dict[str, float]:
    """Validate the complete proposed per-device update and keep only fields differing from source."""
    original = source_values(net, item)
    return {key: value for key, value in validated_values(net, item, values).items() if value != original[key]}


def apply_parameters(net: Any, inventory: dict, parameters: Mapping[str, Mapping[str, float]]) -> dict:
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
            net[item.pp_table].at[int(item.pp_index), key] = value
    return accepted
