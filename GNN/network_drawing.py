"""Source-identified one-line and geographic views for network inspection."""
from __future__ import annotations

from collections import defaultdict
from html import escape
from math import cos, radians

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import grid_atlas_style as atlas
from .one_line_meters import MeterCallout, MeterLayers, add_meter_callouts, branch_meter, bus_meter, device_meter
from .one_line_symbols import (INK, PAPER, add_busbars, add_equipment, add_switches, add_windings,
                               bus_switch_links, place_schematic, winding_paths)

DECISIONS = {"Detected violation": "#b62430", "Missed violation": "#9b3488", "False alert": "#d37a16",
             "In range": "#649387", "GNN alert": "#b62430", "No GNN alert": "#649387"}
KV_COLORS = ["#347d91", "#8863a7", "#568354", "#af7631", "#2b60a6", "#ab4c5c", "#665cb0"]
AC_BUS_COLORS = {"Low": "#115bc4", "High": "#c12c40", "In range": "#277867",
                 "Outside kV scope": "#828d93", "Out of service": "#9a9d9e",
                 "Unsupplied": "#734e91", "Unavailable": "#747b80"}


def _details(row: dict, fields: list[str]) -> str:
    lines = []
    for key in fields:
        value = row.get(key)
        if pd.notna(value):
            shown = f"{value:.5g}" if isinstance(value, (float, np.floating)) else str(value)
            lines.append(f"{escape(key)}: {escape(shown)}")
    return "<br>".join(lines)


def network_figure(buses: pd.DataFrame, branches: pd.DataFrame, *, center_bus: int,
                   focused_branch: str | None, geographic: bool, labels: bool, selectable: bool = False,
                   equipment: pd.DataFrame | None = None, meters: MeterLayers | None = None,
                   project_bus: bool = False) -> go.Figure:
    """Draw all source circuits, with independent midpoint hover and curved parallel schematic paths."""
    fig = go.Figure()
    group = go.Scattermapbox if geographic else (go.Scatter if len(buses) <= 500 else go.Scattergl)
    xkey, ykey = ("lon", "lat") if geographic else ("x", "y")
    ac_colors = atlas.BUS_COLORS if geographic else AC_BUS_COLORS

    def position(x, y) -> dict:
        return {"lon": x, "lat": y} if geographic else {"x": x, "y": y}

    nodes = buses.reset_index(drop=True).set_index("bus_id", drop=False)
    if equipment is not None:
        links = bus_switch_links(equipment, nodes)
        if not links.empty:
            branches = pd.concat([branches, links], ignore_index=True)
    detailed = not geographic and equipment is not None and 0 < len(nodes) <= 80
    interactive_detail = detailed and selectable and meters is not None
    size = 0.
    if detailed:
        nodes, size = place_schematic(nodes, branches)
    xy = nodes[[xkey, ykey]].to_numpy(dtype=float)
    if not len(nodes) or not np.isfinite(xy).all():
        raise ValueError("The displayed buses do not have complete coordinates for this view.")
    default_voltage = sorted(nodes.nominal_kv.dropna().unique())
    kv_colors = {kv: KV_COLORS[i % len(KV_COLORS)] for i, kv in enumerate(default_voltage)}
    unordered = [tuple(sorted((a, b))) for a, b in zip(branches.from_bus, branches.to_bus)]
    totals = defaultdict(int)
    for pair in unordered:
        totals[pair] += 1
    seen = defaultdict(int)
    segments = {}
    mids_x, mids_y, titles = [], [], []
    circuit_hits, circuit_rows = [], []
    view_span = max(float(np.ptp(xy, axis=0).max()), .001)
    sample_density = min(80., 4500 / max(len(branches), 1))
    overload_x, overload_y, overload_labels = [], [], []
    readings = []
    windings = defaultdict(list)
    transformer_markers = []
    screening_fields = {"Screen", "GNN score", "Band intersects violation", "Flagged before AC solve"}
    extra_cols = [k for k in branches.columns if k in screening_fields or k.startswith(("AC ", "DC ", "GNN "))]
    for pair, row in zip(unordered, branches.to_dict("records")):
        a, b = int(row["from_bus"]), int(row["to_bus"])
        xa, ya = nodes.at[a, xkey], nodes.at[a, ykey]
        xb, yb = nodes.at[b, xkey], nodes.at[b, ykey]
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        ordinal = seen[pair] - (totals[pair] - 1) / 2
        seen[pair] += 1
        if not geographic and ordinal:
            direction = 1 if a <= b else -1
            # Open up a pair in a small neighborhood without fanning wider bundles off the sheet.
            spread = .30 if interactive_detail and len(nodes) <= 8 and totals[pair] == 2 else .18
            mx -= (yb - ya) * ordinal * spread * direction
            my += (xb - xa) * ordinal * spread * direction
        status = row["status"]
        decision = row.get("Screen")
        if row.get("AC thermal status") == "Overloaded":
            name, color, width = "Overloaded", atlas.OVERLOAD if geographic else "#ce5614", 4
        elif not row["in_service"]:
            name = status
            color = "#80868a" if "AC status" in buses else "#d54834"
            width = 3
        elif row.get("AC thermal status") in ("Unsupplied", "Unavailable", "Unrated"):
            name, color, width = row["AC thermal status"], "#a2a9af", 2
        elif row["branch_id"] == focused_branch:
            name, color, width = "Selected branch", "#145cb3", 4
        elif decision in DECISIONS and decision not in ("In range", "No GNN alert"):
            name, color, width = decision, DECISIONS[decision], 3
        else:
            name, color, width = str(row["kind"]), "#8099a3" if geographic else "#738c95", 1.4
        xs, ys = segments.setdefault((name, color, width, bool(row["in_service"])), ([], []))
        path = row.get("route_lonlat") if geographic else None
        if isinstance(path, (tuple, list, np.ndarray)) and len(path) >= 2:
            path_x, path_y = np.asarray(path, dtype=float).T
            xs.extend([*path_x, None])
            ys.extend([*path_y, None])
            # Locate the hover marker on the published route, including curved segments.
            distances = np.r_[0., np.cumsum(np.hypot(np.diff(path_x) * cos(radians(my)), np.diff(path_y)))]
            mx, my = (np.interp(distances[-1] / 2, distances, axis) for axis in (path_x, path_y))
        elif detailed and ("transformer" in str(row["kind"]).lower() or row.get("pp_table") == "trafo"):
            mid = np.array([mx, my])
            start, end = np.array([xa, ya]), np.array([xb, yb])
            delta = end - start
            length = np.linalg.norm(delta)
            if length > 0:
                direction = delta / length
                radius = min(size * .9, length / 6)
                edge = direction * (1.65 * radius)
                # Terminate each conductor at the outer edge of its winding.
                xs.extend((xa, mx - edge[0], None, mx + edge[0], xb, None))
                ys.extend((ya, my - edge[1], None, my + edge[1], yb, None))
                windings[color].extend(winding_paths(mid, direction, radius))
        else:
            xs.extend((xa, mx, xb, None))
            ys.extend((ya, my, yb, None))
        mids_x.append(mx)
        mids_y.append(my)
        if meters is not None:
            lines = branch_meter(row, meters, parallel=totals[pair] > 1)
            if lines:
                # Lead parallel readings away from the gap between the conductors.
                below = interactive_detail and my < (ya + yb) / 2
                readings.append(MeterCallout(str(row["branch_id"]), mx, my, lines,
                                            row.get("AC thermal status") == "Overloaded", below))
        if detailed and selectable:
            # Plotly line traces are batched by status. Pick source circuits along the wire
            # while keeping their bus endpoints free for direct bus selection.
            for start in (np.array([xa, ya]), np.array([xb, yb])):
                to_mid = np.array([mx, my]) - start
                count = int(np.ceil(np.linalg.norm(to_mid) * sample_density / view_span))
                for fraction in np.arange(1, count) / max(count, 1):
                    circuit_hits.append(start + fraction * to_mid)
                    circuit_rows.append(len(titles))
        if row.get("AC thermal status") == "Overloaded" and pd.notna(row.get("AC loading (%)")):
            overload_x.append(mx)
            overload_y.append(my + 1.7 * size if detailed else my)
            overload_labels.append(f"{row['AC loading (%)']:.1f}%")
        if not detailed and not geographic and len(nodes) <= 100 and "transformer" in str(row["kind"]).lower():
            transformer_markers.append((mx, my))
        text = f"{escape(str(row['branch_id']))} · {escape(str(row['kind']))}<br>Bus {a} → bus {b}<br>{escape(status)}"
        if pd.notna(row.get("rating_mva")):
            basis = "Rate A" if pd.notna(row.get("source_row")) else "Nominal capacity"
            text += f"<br>{basis} {row['rating_mva']:g} MVA"
        if pd.notna(row.get("rating_ka")):
            text += f"<br>Source current rating {row['rating_ka']:g} kA"
        extra = _details(row, extra_cols)
        titles.append(text + ("<br>" + extra if extra else ""))

    for (name, color, width, in_service), (x, y) in sorted(segments.items(), key=lambda item: item[0][2]):
        line = {"color": color, "width": width}
        if not geographic:
            line["dash"] = "solid" if in_service else "dash"
        fig.add_trace(group(**position(x, y), mode="lines", name=name, line=line, hoverinfo="skip"))
    add_windings(fig, windings)
    if circuit_hits:
        hx, hy = np.array(circuit_hits).T
        indices = branches.branch_id.to_numpy()
        fig.add_trace(group(x=hx, y=hy, mode="markers", name="Circuit inspection", showlegend=False,
                            marker=dict(size=11, color="rgba(0,0,0,0)"), customdata=indices[circuit_rows].tolist(),
                            hovertext=[titles[i] for i in circuit_rows], hovertemplate="%{hovertext}<extra></extra>"))
    if transformer_markers:
        tx, ty = zip(*transformer_markers)
        fig.add_trace(group(x=tx, y=ty, mode="markers", name="Transformer location",
                            marker=dict(symbol="diamond", size=8, color=PAPER, line=dict(width=1.5, color="#63547c")),
                            hoverinfo="skip"))
    if detailed:
        devices_xy = add_equipment(fig, nodes, branches, equipment, size, selectable,
                                   readings=readings if meters and meters.devices else None)
        xy = np.vstack((xy, devices_xy))
        add_switches(fig, nodes, equipment, dict(zip(branches.branch_id, zip(mids_x, mids_y))), size, selectable)
    elif meters and meters.devices and equipment is not None:
        # Whole-network and geographic views have bus locations but no separate symbol positions.
        visible_devices = equipment[equipment.bus_id.isin(nodes.index)]
        for bus, devices in visible_devices.groupby("bus_id", sort=False):
            lines = []
            for item in devices.itertuples():
                power = device_meter(item)
                if power:
                    lines.append(f"{item.equipment_id} · {power}")
            if lines:
                node = nodes.loc[bus]
                readings.append(MeterCallout(str(node.equipment_id), node[xkey], node[ykey], tuple(lines), False))
    if titles:
        fig.add_trace(group(**position(mids_x, mids_y), mode="markers", showlegend=False,
                            marker={"size": 10, "color": "rgba(0,0,0,0.02)"}, text=titles,
                            customdata=branches.branch_id.tolist() if selectable else None,
                            hovertemplate="%{text}<extra></extra>"))
    if overload_labels and labels and meters is None:
        fig.add_trace(group(**position(overload_x, overload_y), mode="text", name="Branch loading",
                            text=overload_labels, textfont=dict(size=12, color=atlas.OVERLOAD if geographic else "#963700"), hoverinfo="skip"))
    bus_fields = [k for k in buses.columns if k in screening_fields or k.startswith(("AC ", "GNN voltage"))]
    node_groups = defaultdict(list)
    for row in nodes.to_dict("records"):
        decision = row.get("Screen")
        if row.get("AC status") in ac_colors:
            label = row["AC status"]
            color = ac_colors[label]
        elif decision in DECISIONS:
            label, color = decision, DECISIONS[decision]
        else:
            label = f"{row['nominal_kv']:g} kV"
            color = kv_colors[row["nominal_kv"]]
        node_groups[label, color].append(row)
    # Draw AC violations last so normal buses at the same station cannot cover them.
    for (label, color), members in sorted(node_groups.items(), key=lambda item: item[0][0] in ("Low", "High")):
        x = [r[xkey] for r in members]
        y = [r[ykey] for r in members]
        info = []
        for r in members:
            heading = f"Bus {r['bus_id']} · {r['nominal_kv']:g} kV"
            if pd.notna(r["name"]) and r["name"] and str(r["name"]) != str(r["bus_id"]):
                heading += f"<br>{escape(str(r['name']))}"
            detail = _details(r, bus_fields)
            info.append(heading + ("<br>" + detail if detail else ""))
        ids = [r["equipment_id"] for r in members] if selectable else info
        if detailed:
            add_busbars(fig, x, y, color, size)
        bus_labels = [str(r["bus_id"]) for r in members]
        if meters is not None:
            bus_labels = [bus_meter(r, labels, meters) for r in members]
            if interactive_detail:
                bus_labels = [text.replace(" · ", "<br>") for text in bus_labels]
        elif detailed and labels and len(nodes) <= 40:
            for i, row in enumerate(members):
                if pd.notna(row.get("AC voltage (pu)")):
                    bus_labels[i] += f" · {row['AC voltage (pu)']:.3f} pu"
        show_text = any(bus_labels) if meters is not None else labels
        fig.add_trace(group(**position(x, y), mode="markers+text" if show_text else "markers",
                            name=label, marker={"color": color, "size": 5 if detailed else 9 if len(nodes) < 100 else 6},
                            text=bus_labels if show_text else None,
                            textposition="bottom center" if detailed else "top center",
                            textfont=dict(color=atlas.INK if geographic else INK, size=13),
                            customdata=ids, hovertext=info if selectable else None,
                            hovertemplate="%{hovertext}<extra></extra>" if selectable else "%{customdata}<extra></extra>"))
    if geographic and len(nodes) > 100 and overload_labels:
        hot = branches.reset_index(drop=True)
        hot = hot.loc[hot["AC thermal status"].eq("Overloaded")].nlargest(6, "AC loading (%)")
        fig.add_trace(group(**position([mids_x[i] for i in hot.index], [mids_y[i] for i in hot.index]),
                            mode="markers", name="Highest overloads", marker=dict(color=atlas.OVERLOAD, size=12),
                            customdata=hot.branch_id.tolist(), text=hot["AC loading (%)"].tolist(),
                            hovertemplate="%{customdata} · %{text:.1f}% loading<extra></extra>"))
    alerts = nodes.loc[nodes["GNN alert"]] if "GNN alert" in nodes else nodes.iloc[0:0]
    if not alerts.empty:
        coords = position(alerts[xkey].tolist(), alerts[ykey].tolist())
        fig.add_trace(group(**coords, mode="markers", name="GNN voltage alert",
                            marker=dict(size=16, color=atlas.GNN_ALERT if geographic else "#733b94"),
                            customdata=alerts.bus_id.tolist(), hovertemplate="GNN voltage alert · bus %{customdata}<extra></extra>"))
        if "AC voltage (pu)" in alerts:
            solved = alerts.dropna(subset=["AC voltage (pu)"])
            if not solved.empty:
                fig.add_trace(group(**position(solved[xkey].tolist(), solved[ykey].tolist()),
                                    mode="markers", showlegend=False, name="AC at GNN alert",
                                    marker=dict(size=8, color=solved["AC status"].map(ac_colors).fillna("#888888").tolist()),
                                    customdata=solved.bus_id.tolist(), text=solved["AC voltage (pu)"].tolist(),
                                    hovertemplate="GNN-flagged bus %{customdata} · AC %{text:.4f} pu<extra></extra>"))
    if center_bus in nodes.index and (len(nodes) <= 100 or project_bus):
        center = nodes.loc[center_bus]
        fig.add_trace(group(**position([center[xkey]], [center[ykey]]), mode="markers+text" if project_bus else "markers",
                            name="Project bus" if project_bus else "Focus bus",
                            text=[f"POI {center_bus}"] if project_bus else None, textposition="bottom right",
                            textfont=dict(color=atlas.GOLD if geographic else INK, size=14),
                            customdata=[center["equipment_id"]] if selectable else None,
                            marker=({"size": 17, "color": "rgba(245,185,66,0.6)"} if geographic
                                    else {"size": 16, "symbol": "circle-open", "color": "#243c76", "line": {"width": 2}}),
                            hoverinfo="skip"))
    fig.update_layout(height=465 if meters is not None else 510, margin=dict(l=4, r=4, t=4, b=2), hovermode="closest",
                      clickmode="event+select" if selectable else "event",
                      legend=dict(orientation="h", yanchor="top", y=-.015), showlegend=True)
    if geographic:
        lon, lat = xy.T
        fig.update_layout(mapbox=dict(style=atlas.BASEMAP_STYLE, **atlas.atlas_viewport(lon, lat)),
                          height=520, paper_bgcolor=atlas.NAVY, font=dict(color=atlas.INK),
                          legend=dict(font=dict(color=atlas.INK), bgcolor=atlas.NAVY),
                          hoverlabel=dict(bgcolor=atlas.NAVY, font=dict(color=atlas.INK)))
    else:
        # Plotly autorange can clip offline/isolated elements and scale a three-bus pocket to a few pixels.
        minimum_span = max(float(np.ptp(xy, axis=0).max()) * .10, 8 * size, .01)
        ranges = []
        for axis in xy.T:
            middle = (axis.min() + axis.max()) / 2
            radius = max(float(np.ptp(axis)) / 2, minimum_span / 2)
            padding = max(radius * .14, 2.2 * size)
            ranges.append([middle - radius - padding, middle + radius + padding])
        fig.update_layout(dragmode="pan", xaxis=dict(visible=False, range=ranges[0]),
                          yaxis=dict(visible=False, range=ranges[1], scaleanchor="x", scaleratio=1),
                          paper_bgcolor=PAPER, plot_bgcolor=PAPER, font=dict(color=INK),
                          legend=dict(font=dict(color=INK), bgcolor=PAPER),
                          hoverlabel=dict(bgcolor="#fff", font=dict(color=INK)))
        if interactive_detail:
            # The component key already identifies the source. Refit when the extent or focus
            # changes, but preserve the engineer's pan/zoom through meter and selection reruns.
            revision = f"{center_bus}:{focused_branch}:{tuple(nodes.index)}"
            fig.update_xaxes(uirevision=revision)
            fig.update_yaxes(uirevision=revision)
            fig.update_layout(meta={"schematic": True}, font=dict(family="system-ui, sans-serif"),
                              margin=dict(l=18, r=18, t=12, b=6),
                              legend=dict(x=.5, xanchor="center", font=dict(size=12)))
    add_meter_callouts(fig, readings, xy, geographic=geographic, selectable=selectable, webgl=group is go.Scattergl)
    return fig
