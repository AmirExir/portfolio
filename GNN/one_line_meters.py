"""Signed terminal readings and label placement for the electrical one-line and atlas."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import grid_atlas_style as atlas


@dataclass(frozen=True)
class MeterLayers:
    """Independent display settings for solved AC readings and a matched working-case GNN screen."""
    mw: bool = False
    mvar: bool = False
    thermal: bool = False
    voltage: bool = False
    terminal: str = "From bus"
    devices: bool = False
    angle: bool = False
    gnn: bool = False

    def __post_init__(self) -> None:
        if self.terminal not in ("From bus", "To bus", "Both ends"):
            raise ValueError("Choose the source from bus, to bus, or both ends.")


@dataclass(frozen=True)
class MeterCallout:
    """An identifiable meter at a device, circuit midpoint or atlas location."""
    uid: str
    x: float
    y: float
    lines: tuple[str, ...]
    overloaded: bool
    below: bool = False


def _available(value: Any) -> bool:
    return pd.notna(value) and isfinite(float(value))


def _signed(value: float, unit: str) -> str:
    shown = f"{value:+.4g}"
    if abs(value) < 1e-6:
        shown = "0" if value == 0 else "≈0"
    return f"{shown} {unit}"


def device_meter(item: Any) -> str:
    """Read calculated device injection fields exclusively, retaining their bus-oriented sign."""
    powers = []
    for field, unit in (("solved_p_mw", "MW"), ("solved_q_mvar", "Mvar")):
        value = getattr(item, field, None)
        if _available(value):
            powers.append(_signed(value, unit))
    return " / ".join(powers)


def bus_meter(row: dict, numbers: bool, layers: MeterLayers) -> str:
    """Display selected AC magnitude and phase with the independently labeled GNN estimate."""
    parts = [str(row["bus_id"])] if numbers else []
    voltage = row.get("AC voltage (pu)")
    if (_available(voltage) and voltage > 0
            and row.get("AC status") not in {"Unavailable", "Out of service", "Unsupplied"}):
        if layers.voltage:
            parts.append(f"V {100 * voltage:.2f}%")
        angle = row.get("AC angle (°)")
        if layers.angle and _available(angle):
            parts.append(f"∠ {angle:+.2f}°")
    estimate = row.get("GNN voltage (pu)")
    if layers.gnn and _available(estimate):
        parts.append(f"GNN {100 * estimate:.2f}%")
    return " · ".join(parts)


def branch_meter(row: dict, layers: MeterLayers, *, parallel: bool) -> tuple[str, ...]:
    """Use actual source-oriented terminal injections and the study's applied rating."""
    lines = []
    ends = {"From bus": ("from",), "To bus": ("to",), "Both ends": ("from", "to")}[layers.terminal]
    if layers.mw or layers.mvar:
        for end in ends:
            powers = []
            for enabled, unit in ((layers.mw, "MW"), (layers.mvar, "Mvar")):
                value = row.get(f"AC {end} ({unit})")
                if enabled and _available(value):
                    powers.append(_signed(value, unit))
            if powers:
                lines.append(f"Bus {int(row[end + '_bus'])} · " + " / ".join(powers))
    loading = row.get("AC loading (%)")
    if layers.thermal and _available(loading):
        lines.append(f"{loading:.1f}% load")
    estimate = row.get("GNN loading (%)")
    if layers.gnn and _available(estimate):
        lines.append(f"GNN {estimate:.1f}% load")
    if lines and parallel:
        ckt = row.get("circuit_id")
        source = f"Ckt {ckt}" if pd.notna(ckt) and str(ckt).strip() else str(row["branch_id"])
        lines[0] = f"{source} · {lines[0]}"
    return tuple(lines)


def _overlap(box: tuple, other: tuple) -> float:
    return max(0., min(box[2], other[2]) - max(box[0], other[0])) * max(
        0., min(box[3], other[3]) - max(box[1], other[1]))


def _fitted_leaders(fig: go.Figure, readings: list[MeterCallout], symbol_xy: np.ndarray) -> list[dict]:
    """Estimate text bounds for standalone charts without the interactive layout component."""
    xrange, yrange = fig.layout.xaxis.range, fig.layout.yaxis.range
    origin = np.array([np.mean(xrange), np.mean(yrange)])
    width_px, height_px = 840, fig.layout.height - 65
    scale = min(width_px / np.ptp(xrange), height_px / np.ptp(yrange))
    points = (symbol_xy - origin) * [scale, -scale]
    occupied = [(x - 39, y - 7, x + 39, y + 17) for x, y in points]
    border = (-width_px / 2 + 3, -height_px / 2 + 3, width_px / 2 - 3, height_px / 2 - 3)
    leaders = []
    for reading in readings:
        lines = reading.lines
        width = max(len(line) for line in lines) * 6.2 + 10
        height = len(lines) * 14 + 5
        x, y = (np.array([reading.x, reading.y]) - origin) * [scale, -scale]
        offsets = [(0, -height / 2 - 8), (0, height / 2 + 8),
                   (width / 2 + 7, 0), (-width / 2 - 7, 0)]
        for gap in (8, 30, 59, 95, 145):
            offsets.extend((sx * (width / 2 + 4), sy * (height / 2 + gap))
                           for sx in (0, 1, -1) for sy in (-1, 1))
        choices = []
        for dx, dy in offsets:
            box = (x + dx - width / 2, y + dy - height / 2, x + dx + width / 2, y + dy + height / 2)
            cost = sum(_overlap(box, other) for other in occupied)
            cost += width * height - _overlap(box, border) + .05 * (abs(dx) + abs(dy))
            choices.append((cost, dx, dy, box))
        _, dx, dy, box = min(choices, key=lambda c: c[0])
        occupied.append(box)
        leaders.append(dict(ax=reading.x + dx / scale, ay=reading.y - dy / scale, axref="x", ayref="y"))
    return leaders


def add_meter_callouts(fig: go.Figure, readings: list[MeterCallout], symbol_xy: np.ndarray,
                       *, geographic: bool, selectable: bool, webgl: bool) -> None:
    """Place compact readable callouts on small schematics and batch labels on wider views."""
    if not readings:
        return
    if geographic or len(readings) > 80:
        # A map or whole-system view needs a small number of traces while panning and zooming.
        colors = (atlas.INK, atlas.OVERLOAD) if geographic else ("#193e53", "#a7370a")
        for overloaded, color in zip((False, True), colors):
            rows = [r for r in readings if r.overloaded == overloaded]
            if not rows:
                continue
            x, y = [r.x for r in rows], [r.y for r in rows]
            coords = dict(lon=x, lat=y) if geographic else dict(x=x, y=y)
            trace = go.Scattermapbox if geographic else (go.Scattergl if webgl else go.Scatter)
            separator = "\n" if geographic else "<br>"
            fig.add_trace(trace(**coords, mode="text", name="AC measurements", showlegend=False,
                                text=[separator.join(escape(line) for line in r.lines) for r in rows],
                                textposition="top center", textfont=dict(size=11, color=color),
                                customdata=[r.uid for r in rows] if selectable else None, hoverinfo="skip"))
        return

    has_power = any("MW" in line or "Mvar" in line for label in readings for line in label.lines)
    # Allow a deeper sheet when both circuits and their meters fill the working viewport.
    height = min(850, max(470, 330 + 17 * len(readings))) if has_power else 470
    fig.update_layout(height=height)
    # For interactive schematics the component measures the actual label and viewport bounds.
    interactive = bool(fig.layout.meta and fig.layout.meta.get("schematic"))
    fitted = [] if interactive else _fitted_leaders(fig, readings, symbol_xy)
    annotations = []
    for index, reading in enumerate(readings):
        lines = reading.lines
        if interactive and len(lines) == 1 and lines[0].endswith("% load") and " · " in lines[0]:
            lines = tuple(lines[0].rsplit(" · ", 1))
        if interactive:
            leader = dict(ax=0, ay=(1 if reading.below else -1) * (26 + 8 * len(lines)),
                          axref="pixel", ayref="pixel")
        else:
            leader = fitted[index]
        accent = "#a7370a" if reading.overloaded else "#315463"
        annotations.append(dict(name=reading.uid, x=reading.x, y=reading.y,
                                **leader, xref="x", yref="y", xanchor="center", yanchor="middle",
                                text="<br>".join(escape(line) for line in lines), align="center" if interactive else "left",
                                showarrow=True, arrowhead=0, arrowwidth=.8, arrowcolor=accent, captureevents=False,
                                font=dict(size=12 if interactive else 11, color=accent), bgcolor="rgba(255,255,255,.97)",
                                borderpad=4 if interactive else 2,
                                bordercolor="#d68661" if reading.overloaded else "#c4d4db", borderwidth=1))
    fig.update_layout(annotations=annotations)
