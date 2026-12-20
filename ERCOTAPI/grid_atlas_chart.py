"""Plotly presentation shared by the regional and Texas public reference maps."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Mapping, NamedTuple

import pandas as pd
import plotly.graph_objects as go


PUBLIC_LAYERS = ("Power plant", "Substation", "Autotransformer")
CONTEXT_LAYERS = ("Data-center context", "Price-hub context")

# The same fuel always has the same color, even when other traces are filtered out.
FUEL_COLORS = {
    "Natural gas": "#e6a28d",
    "Wind": "#61cabb",
    "Solar": "#d9be82",
    "Battery": "#bba4ea",
    "Coal": "#b59d91",
    "Hydro": "#83c7e4",
    "Biomass": "#b3ce83",
    "Nuclear": "#e898ba",
    "Petroleum": "#d88964",
    "Other / unknown": "#c4cbd5",
}


class _LineBand(NamedTuple):
    minimum_kv: float
    label: str
    color: str
    width: float
    opacity: float


# Descending legend order. Draw in reverse so lower-voltage or unknown paths
# cannot overpaint an entire high-voltage corridor on the simplified geometry.
_BANDS = (
    _LineBand(765, "765+ kV", "#ef7496", 2.4, 0.95),
    _LineBand(500, "500–764 kV", "#fa923c", 2.1, 0.94),
    _LineBand(345, "345–499 kV", "#39ce75", 1.9, 0.94),
    _LineBand(230, "230–344 kV", "#ac83ed", 1.5, 0.88),
    _LineBand(138, "138–229 kV", "#429afb", 1.2, 0.83),
    _LineBand(69, "69–137 kV", "#db7364", 1.0, 0.75),
    _LineBand(0, "Below 69 kV", "#42b5b5", 0.9, 0.74),
)
_UNKNOWN = _LineBand(0, "Unknown voltage", "#9ca8b8", 1.0, 0.64)


def known_voltage(value: Any) -> float | None:
    """Keep positive finite public kV, leaving unavailable voltage unknown."""
    try:
        voltage = float(value)
    except (TypeError, ValueError):
        return None
    return voltage if math.isfinite(voltage) and voltage > 0 else None


def voltage_band(value: Any) -> str:
    """Return the legend band for a public line or a station's maximum kV."""
    voltage = known_voltage(value)
    if voltage is None:
        return _UNKNOWN.label
    return next(band.label for band in _BANDS if voltage >= band.minimum_kv)


def plant_capacity_label(plant: Mapping[str, Any]) -> str:
    """Describe the builder's capacity basis without calling every value installed."""
    capacity = plant.get("capacity_mw")
    if capacity is None:
        return "Capacity unavailable"
    basis = "capacity"
    if plant.get("country") != "CA":
        if plant.get("installed_mw") is not None:
            basis = "installed"
        elif plant.get("summer_mw") is not None:
            basis = "summer capacity"
    return f"{float(capacity):,.1f} MW {basis}"


def plant_diameter(capacity_mw: float | None) -> float:
    """Fixed screen pixels with a capped square-root scale and a visible floor."""
    if capacity_mw is None or not math.isfinite(capacity_mw) or capacity_mw <= 0:
        return 3.2
    return min(9.2, 3.2 + math.sqrt(capacity_mw) / 10)


def _line_detail(line: Mapping[str, Any]) -> str:
    voltage = known_voltage(line.get("voltage"))
    details = [
        line.get("name"),
        f"{voltage:g} kV" if voltage is not None else "Voltage unknown",
        line.get("owner"), line.get("operator"), line.get("status"), line.get("country"),
    ]
    if line.get("voltage_source"):
        details.append(line.get("voltage_match_status") or line["voltage_source"])
        if line.get("voltage_match_confidence") is not None:
            details.append(f"{float(line['voltage_match_confidence']):.0%} confidence")
    return " · ".join(str(value) for value in details if value)


def _add_lines(fig: go.Figure, lines: Iterable[Mapping[str, Any]]) -> None:
    grouped = defaultdict(list)
    for record in lines:
        grouped[voltage_band(record.get("voltage"))].append(record)
    for rank, band in reversed(list(enumerate((*_BANDS, _UNKNOWN)))):
        if band.label not in grouped:
            continue
        latitudes, longitudes, hover_text = [], [], []
        for record in grouped[band.label]:
            detail = _line_detail(record)
            for path in record.get("paths", []):
                longitudes.extend(point[0] for point in path)
                latitudes.extend(point[1] for point in path)
                hover_text.extend([detail] * len(path))
                # Keep separate paths disconnected, including within one record.
                longitudes.append(None)
                latitudes.append(None)
                hover_text.append(None)
        fig.add_trace(go.Scattermap(
            lat=latitudes, lon=longitudes, mode="lines",
            line={"width": band.width, "color": band.color},
            opacity=band.opacity, name=f"Lines · {band.label}", legendrank=rank,
            text=hover_text, hovertemplate="%{text}<extra></extra>",
        ))


def _add_facilities(fig: go.Figure, facilities: pd.DataFrame) -> None:
    # Scattermap supports data-driven marker sizes on circles. Sprite icons
    # depend on the basemap and cannot reliably show a per-facility size array.
    def add_points(
        group: pd.DataFrame, name: str, color: str, sizes: pd.Series | float,
        opacity: float, rank: int,
    ) -> None:
        fig.add_trace(go.Scattermap(
            lat=group["lat"], lon=group["lon"], mode="markers",
            name=name, legendrank=rank,
            marker={
                "symbol": "circle", "size": sizes, "sizemode": "diameter",
                "color": color, "opacity": opacity,
            },
            customdata=group[["type", "detail", "source"]],
            text=group["name"],
            hovertemplate=(
                "<b>%{text}</b><br>%{customdata[0]}<br>%{customdata[1]}"
                "<br>%{customdata[2]}<extra></extra>"
            ),
        ))

    stations = facilities[facilities["layer"] == "Substation"]
    if not stations.empty:
        kv = pd.to_numeric(stations["voltage"], errors="coerce")
        sizes = (2 + kv / 155).clip(upper=5.5).fillna(2)
        add_points(stations, "Substation", "#d8e2ef", sizes, 0.67, 30)

    plants = facilities[facilities["layer"] == "Power plant"]
    for fuel, group in plants.groupby("type", dropna=False):
        capacity = pd.to_numeric(group["capacity_mw"], errors="coerce")
        color = FUEL_COLORS.get(fuel, FUEL_COLORS["Other / unknown"])
        add_points(group, f"Plant · {fuel}", color, capacity.map(plant_diameter), 0.89, 20)

    transformers = facilities[facilities["layer"] == "Autotransformer"]
    if not transformers.empty:
        kv = pd.to_numeric(transformers["voltage"], errors="coerce")
        sizes = (5 + kv / 155).clip(upper=9).fillna(5)
        add_points(transformers, "Autotransformer", "#ff60b0", sizes, 0.96, 31)
    for layer, color in zip(CONTEXT_LAYERS, ("#c084fc", "#fbbf24")):
        group = facilities[facilities["layer"] == layer]
        if not group.empty:
            add_points(group, layer, color, 10, 0.92, 40)


def add_infrastructure(
    fig: go.Figure,
    lines: Iterable[Mapping[str, Any]],
    facilities: pd.DataFrame,
) -> None:
    """Add filtered infrastructure above any boundaries and a native Plotly legend."""
    _add_lines(fig, lines)
    _add_facilities(fig, facilities)
    fig.update_layout(
        height=750, margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="#101c2a", hoverdistance=8,
        hoverlabel={"bgcolor": "#101c2a", "font": {"color": "#f1f5f9"}},
        showlegend=True,
        legend={
            "orientation": "h", "yanchor": "top", "y": -0.015,
            "xanchor": "left", "x": 0.01, "itemsizing": "constant",
            "bgcolor": "#101c2a", "font": {"color": "#e2e8f0", "size": 11},
            "itemclick": "toggle", "itemdoubleclick": "toggleothers",
            "groupclick": "toggleitem",
        },
    )
