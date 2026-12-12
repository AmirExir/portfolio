"""Geometry for the interactive electrical one-line. All coordinates are schematic."""
from __future__ import annotations

from collections import defaultdict
from html import escape

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .one_line_meters import MeterCallout, device_meter

PAPER = "#fbfcfd"
INK = "#233447"
_DEVICE_NAMES = {"ext_grid": "Reference source", "gen": "Generator", "sgen": "Static generator",
                 "load": "Load", "shunt": "Shunt"}
_DEVICE_COLORS = {"ext_grid": "#23685a", "gen": "#23685a", "sgen": "#23685a",
                  "load": "#885222", "shunt": "#536192"}
# Unit vectors indexed clockwise on screen. Bottom is kept clear for the bus label.
_ANGLES = np.radians([90, 45, 135, 0, 180, -35, -145, -65, -115])
_PORTS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def place_schematic(nodes: pd.DataFrame, branches: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Lay out the visible topology independently of GIS scale, and return a legible symbol size."""
    graph = nx.Graph()
    graph.add_nodes_from(sorted(nodes.index))
    graph.add_edges_from(branches[["from_bus", "to_bus"]].itertuples(index=False, name=None))
    # Each island gets its own drawing extent. Line lengths have no electrical or geographic units.
    positions = {}
    offset = 0.
    for component in nx.connected_components(graph):
        local = graph.subgraph(component)
        layout = nx.kamada_kawai_layout(local)
        points = np.array(list(layout.values()))
        if len(points) > 1:
            # Use the wide axis of an engineering display. Fix the sign to keep repeat visits stable.
            _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
            along = axes[0]
            if along[np.argmax(np.abs(along))] < 0:
                along = -along
            points = points @ np.column_stack((along, [-along[1], along[0]]))
        scale = np.sqrt(len(component))
        xmin, xmax = points[:, 0].min(), points[:, 0].max()
        for bus, (x, y) in zip(layout, points):
            positions[bus] = ((x - xmin) * scale + offset, y * scale)
        offset += (xmax - xmin) * scale + 2.
    nodes = nodes.copy()
    points = np.array([positions[bus] for bus in nodes.index])
    nodes[["x", "y"]] = points
    if len(points) == 1:
        return nodes, .16
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    local_size = float(np.quantile(distances.min(axis=1), .25)) * .095
    return nodes, min(local_size, float(np.ptp(points, axis=0).max()) * .028)


def _lines(fig: go.Figure, name: str, color: str, paths: list, *, legend: bool, width: float = 1.6) -> None:
    x, y = [], []
    for path in paths:
        px, py = np.asarray(path).T
        x.extend([*px, None])
        y.extend([*py, None])
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=width),
                             hoverinfo="skip", showlegend=legend))


def winding_paths(center: np.ndarray, direction: np.ndarray, radius: float) -> list[np.ndarray]:
    """Draw the conventional pair of overlapping winding circles along the circuit axis."""
    circle = np.linspace(0, 2 * np.pi, 37)
    shape = radius * np.column_stack((np.cos(circle), np.sin(circle)))
    return [center + sign * .65 * radius * direction + shape for sign in (-1, 1)]


def _glyph(table: str) -> list[np.ndarray]:
    # Origin is the center of the device. The connecting lead approaches from x < 0.
    if table in {"gen", "sgen", "ext_grid"}:
        angle = np.linspace(0, 2 * np.pi, 37)
        wave = np.linspace(-.65, .65, 21)
        boundary = (np.column_stack((np.cos(angle), np.sin(angle))) if table != "ext_grid" else
                    np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.], [-1., -1.]]))
        return [boundary, np.column_stack((wave, .34 * np.sin(wave * np.pi / .65)))]
    if table == "load":
        return [np.array([[-.7, -.85], [-.7, .85], [1., 0.], [-.7, -.85]])]
    # A generic impedance to ground also represents a shunt with an unspecified sign.
    return [np.array([[-.85, -.48], [-.85, .48], [.5, .48], [.5, -.48], [-.85, -.48]]),
            np.array([[.5, 0.], [.95, 0.]]), np.array([[.95, -.65], [.95, .65]]),
            np.array([[1.2, -.38], [1.2, .38]])]


def add_equipment(fig: go.Figure, nodes: pd.DataFrame, branches: pd.DataFrame, equipment: pd.DataFrame,
                  size: float, selectable: bool, readings: list[MeterCallout] | None = None) -> np.ndarray:
    """Connect visible one-terminal devices and return their centers for fitting the viewport."""
    devices = equipment[equipment.pp_table.isin(_DEVICE_NAMES) & equipment.bus_id.isin(nodes.index)]
    neighbors = defaultdict(list)
    for a, b in branches[["from_bus", "to_bus"]].itertuples(index=False, name=None):
        neighbors[a].append(b)
        neighbors[b].append(a)
    coords = {row.bus_id: np.array([row.x, row.y]) for row in nodes.itertuples()}
    paths = defaultdict(list)
    points, ids, info = [], [], []
    for bus, group in devices.groupby("bus_id", sort=False):
        origin = coords[bus]
        vectors = [coords[n] - origin for n in neighbors[bus]]
        conductors = [v / np.linalg.norm(v) for v in vectors if np.linalg.norm(v) > 0]
        conductors.append(np.array([0., -1.]))
        available = []
        for i, item in enumerate(group.itertuples()):
            # Prefer a free sector facing away from existing wires and adjacent device symbols.
            if not available:
                available = list(range(len(_PORTS)))
                occupied = conductors.copy()
            index = int(np.argmin(np.max(_PORTS[available] @ np.asarray(occupied).T, axis=1)))
            direction = _PORTS[available.pop(index)]
            occupied.append(direction)
            center = origin + direction * size * (2.9 + 2.5 * (i // len(_PORTS)))
            table = item.pp_table
            enabled = getattr(item, "working_in_service", item.in_service)
            bus_status = nodes.at[bus, "AC status"] if "AC status" in nodes else None
            if not enabled:
                status, name = "Out of service", "Offline device"
            elif not nodes.at[bus, "in_service"]:
                status, name = "Bus out of service", "Offline device"
            elif bus_status in ("Unsupplied", "Unavailable"):
                status, name = bus_status, f"{bus_status} device"
            else:
                status, name = "In service", _DEVICE_NAMES[table]
            live = status == "In service"
            color = _DEVICE_COLORS[table] if live else "#89919a"
            drawing = paths[name, color]
            side = np.array([-direction[1], direction[0]])
            basis = np.stack((direction, side))
            lead = .7 if table == "load" else .85 if table == "shunt" else 1.
            drawing.append([origin, center - direction * size * lead])
            drawing.extend(center + size * shape @ basis for shape in _glyph(table))
            points.append(center)
            ids.append(item.equipment_id)
            title = [escape(str(item.equipment_id)), f"{escape(str(item.kind))} · Bus {int(bus)}", status]
            power = device_meter(item) if live else None
            if power:
                title.append(f"Solved injection into bus {int(bus)} · {power}")
                if readings is not None:
                    readings.append(MeterCallout(str(item.equipment_id), *center, (str(item.equipment_id), power), False))
            for field, unit in (("p_mw", "MW"), ("q_mvar", "Mvar"), ("vm_pu", "pu")):
                value = getattr(item, field, None)
                if pd.notna(value):
                    title.append(f"Case setpoint {value:g} {unit}")
            info.append("<br>".join(title))
    for (name, color), strokes in paths.items():
        _lines(fig, name, color, strokes, legend=True)
    if points:
        x, y = np.array(points).T
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Equipment inspection", showlegend=False,
                                 marker=dict(size=13, color="rgba(0,0,0,0.01)"),
                                 customdata=ids if selectable else None, hovertext=info,
                                 hovertemplate="%{hovertext}<extra></extra>"))
    return np.asarray(points).reshape(-1, 2)


def add_busbars(fig: go.Figure, x: list, y: list, color: str, size: float) -> None:
    """Draw each bus as a short horizontal conductor in its voltage or result color."""
    paths = [((cx - size, cy), (cx + size, cy)) for cx, cy in zip(x, y)]
    _lines(fig, "Busbars", color, paths, legend=False, width=4.)


def add_windings(fig: go.Figure, paths: dict) -> None:
    """Draw winding symbols with the circuit's service or study-result color."""
    for color, strokes in paths.items():
        _lines(fig, "Transformer windings", color, strokes, legend=False)


def bus_switch_links(equipment: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    """Expose a true two-bus switch as a drawing connection with its own source ID."""
    switches = equipment[equipment.pp_table.eq("switch") & equipment.from_bus.isin(nodes.index)
                         & equipment.to_bus.isin(nodes.index)].copy()
    if switches.empty:
        return switches
    closed = switches.get("working_in_service", switches.in_service).astype(bool)
    live = nodes.index[nodes.in_service]
    switches["in_service"] = closed & switches.from_bus.isin(live) & switches.to_bus.isin(live)
    switches["status"] = np.where(~closed, "Open switch", np.where(switches.in_service, "Closed", "Bus out of service"))
    switches["branch_id"] = switches.equipment_id
    switches["kind"] = "Bus switch"
    return switches


def add_switches(fig: go.Figure, nodes: pd.DataFrame, equipment: pd.DataFrame, midpoints: dict,
                 size: float, selectable: bool) -> None:
    """Show disconnect contacts on the controlled circuit or between the two source buses."""
    switches = equipment[equipment.pp_table.eq("switch") & equipment.bus_id.isin(nodes.index)]
    strokes, gaps = defaultdict(list), []
    points, ids, info = [], [], []
    for item in switches.itertuples():
        bus_link = pd.notna(item.to_bus)
        key = item.equipment_id if bus_link else item.branch_id
        if key not in midpoints:
            continue
        origin = nodes.loc[item.bus_id, ["x", "y"]].to_numpy(dtype=float)
        delta = np.asarray(midpoints[key]) - origin
        length = np.linalg.norm(delta)
        if length == 0:
            continue
        toward = delta / length
        normal = np.array([-toward[1], toward[0]])
        center = origin + delta * (1. if bus_link else .44)
        radius = min(size * .84, length * .16)
        left, right = center - radius * toward, center + radius * toward
        gaps.append([left, right])
        closed = getattr(item, "working_in_service", item.in_service)
        name, color = ("Closed switch", "#394959") if closed else ("Open switch contact", "#b85218")
        paths = strokes[name, color]
        paths.append([left, right if closed else right + .94 * radius * normal - .4 * radius * toward])
        angle = np.linspace(0, 2 * np.pi, 13)
        contact = radius * .18 * np.column_stack((np.cos(angle), np.sin(angle)))
        paths.extend([left + contact, right + contact])
        points.append(center)
        ids.append(item.equipment_id)
        terminal = f"Buses {int(item.bus_id)} and {int(item.to_bus)}" if bus_link else f"Bus {int(item.bus_id)} · {escape(str(key))}"
        info.append(f"{escape(str(item.equipment_id))} · {'Closed' if closed else 'Open'}<br>{terminal}")
    if gaps:
        _lines(fig, "Contact gap", PAPER, gaps, legend=False, width=6.)
        for (name, color), paths in strokes.items():
            _lines(fig, name, color, paths, legend=True)
        x, y = np.array(points).T
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Switch inspection", showlegend=False,
                                 marker=dict(size=12, color="rgba(0,0,0,0.01)"), customdata=ids if selectable else None,
                                 hovertext=info, hovertemplate="%{hovertext}<extra></extra>"))
