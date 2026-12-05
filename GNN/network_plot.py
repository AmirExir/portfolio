"""Source-identified one-line and geographic views for network inspection."""
from __future__ import annotations

from collections import defaultdict
from html import escape
from math import cos, log2, radians

import numpy as np
import pandas as pd
import plotly.graph_objects as go


DECISIONS = {"Detected violation": "#b62430", "Missed violation": "#9b3488", "False alert": "#d37a16",
             "In range": "#649387", "GNN alert": "#b62430", "No GNN alert": "#649387"}
KV_COLORS = ["#347d91", "#8863a7", "#568354", "#af7631", "#2b60a6", "#ab4c5c", "#665cb0"]
AC_BUS_COLORS = {"Low": "#115bc4", "High": "#c12c40", "In range": "#277867",
                 "Outside kV scope": "#828d93", "Out of service": "#9a9d9e",
                 "Unsupplied": "#734e91", "Unavailable": "#747b80"}


def screen_values(rows: pd.DataFrame, kind: str, case_hash: str) -> tuple[str, pd.DataFrame]:
    """Derive diagram attributes from one screen and honor its reference-solve status."""
    if rows.empty or set(rows.source_case_sha256) != {case_hash}:
        raise ValueError("The screen results do not match the displayed source case.")
    if kind == "transmission_voltage":
        keys = rows.source_bus_id.astype(int)
        prediction = rows.predicted_voltage_violation
        verified = set(rows.verification_status) == {"solved_within_study_acceptance"}
        measurements = {"GNN score": rows.uncalibrated_violation_score}
        if verified:
            actual = rows.verified_voltage_violation
            measurements["AC voltage (pu)"] = rows.verified_voltage_pu
    elif kind == "transmission_thermal":
        keys = "branch:" + rows.matpower_branch_row_1based.astype(str)
        prediction = rows.gnn_alarm
        verified = set(rows.verification_status) == {"accepted"}
        measurements = {"GNN score": rows.uncalibrated_gnn_violation_score,
                        "DC loading (% rating A)": rows.dc_estimated_loading_percent,
                        "DC physical alert": rows.dc_physical_alarm, "DC validation alert": rows.dc_validation_alarm}
        if verified:
            actual = rows.verified_ac_thermal_violation
            measurements["AC loading (% rating A)"] = rows.verified_ac_loading_percent
            measurements["AC max terminal MVA"] = rows.source_rate_a_mva * rows.verified_ac_loading_percent / 100
    elif kind in ("feeder_voltage", "feeder_thermal"):
        voltage = kind == "feeder_voltage"
        keys = rows.entity_id.str.removeprefix("bus:").astype(int) if voltage else rows.entity_id
        prediction = rows.point_violation
        verified = rows.ac_verified.eq(True).all()
        metric, desc = ("vm_pu", "voltage (pu)") if voltage else ("loading_percent", "loading (% rated current)")
        measurements = {f"GNN {desc}": rows[f"predicted_{metric}"]}
        measurements["Band intersects violation"] = rows.review_band_intersects_violation
        measurements["Flagged before AC solve"] = rows.pre_solve_requires_ac_review
        if verified:
            actual = rows.ac_violation
            measurements[f"AC {desc}"] = rows[f"ac_{metric}"]
    else:
        raise ValueError("Unknown network screen.")
    if keys.duplicated().any() or prediction.isna().any():
        raise ValueError("The screen contains duplicate equipment IDs or incomplete decisions.")
    flag = prediction.to_numpy(dtype=bool)
    if verified:
        if actual.isna().any():
            raise ValueError("The accepted reference has missing decisions.")
        truth = actual.to_numpy(dtype=bool)
        decisions = np.select([flag & truth, ~flag & truth, flag & ~truth],
                              ["Detected violation", "Missed violation", "False alert"], default="In range")
    else:
        decisions = np.where(flag, "GNN alert", "No GNN alert")
    result = pd.DataFrame({k: v.to_numpy() for k, v in measurements.items()}, index=keys.to_numpy())
    result["Screen"] = decisions
    return ("bus_id" if kind.endswith("voltage") else "branch_id"), result


def _details(row: dict, fields: list[str]) -> str:
    lines = []
    for key in fields:
        value = row.get(key)
        if pd.notna(value):
            shown = f"{value:.5g}" if isinstance(value, (float, np.floating)) else str(value)
            lines.append(f"{escape(key)}: {escape(shown)}")
    return "<br>".join(lines)


def _view_zoom(lon: np.ndarray, lat: np.ndarray) -> float:
    """Fit a neighborhood using the Web Mercator tile scale and the chart's shorter axis."""
    span = max(float(np.ptp(lon)), float(np.ptp(lat)) / max(.15, cos(radians(float(lat.mean())))), .001)
    return max(0, min(15, log2(360 / span) - 1))


def network_figure(buses: pd.DataFrame, branches: pd.DataFrame, *, center_bus: int,
                   focused_branch: str | None, geographic: bool, labels: bool, selectable: bool = False) -> go.Figure:
    """Draw all source circuits, with independent midpoint hover and curved parallel schematic paths."""
    fig = go.Figure()
    group = go.Scattermapbox if geographic else go.Scattergl
    xkey, ykey = ("lon", "lat") if geographic else ("x", "y")

    def position(x, y) -> dict:
        return {"lon": x, "lat": y} if geographic else {"x": x, "y": y}

    nodes = buses.reset_index(drop=True).set_index("bus_id", drop=False)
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
    overload_x, overload_y, overload_labels = [], [], []
    transformer_x, transformer_y = [], []
    screening_fields = {"Screen", "GNN score", "Band intersects violation", "Flagged before AC solve"}
    extra_cols = [k for k in branches.columns if k in screening_fields or k.startswith(("AC ", "DC ", "GNN loading"))]
    for pair, row in zip(unordered, branches.to_dict("records")):
        a, b = int(row["from_bus"]), int(row["to_bus"])
        xa, ya = nodes.at[a, xkey], nodes.at[a, ykey]
        xb, yb = nodes.at[b, xkey], nodes.at[b, ykey]
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        ordinal = seen[pair] - (totals[pair] - 1) / 2
        seen[pair] += 1
        if not geographic and ordinal:
            direction = 1 if a <= b else -1
            mx -= (yb - ya) * ordinal * .18 * direction
            my += (xb - xa) * ordinal * .18 * direction
        status = row["status"]
        decision = row.get("Screen")
        if row.get("AC thermal status") == "Overloaded":
            name, color, width = "Overloaded", "#ce5614", 4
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
            name, color, width = str(row["kind"]), "#738c95", 1.4
        xs, ys = segments.setdefault((name, color, width, bool(row["in_service"])), ([], []))
        path = row.get("route_lonlat") if geographic else None
        if isinstance(path, (tuple, list, np.ndarray)) and len(path) >= 2:
            path_x, path_y = np.asarray(path, dtype=float).T
            xs.extend([*path_x, None])
            ys.extend([*path_y, None])
            # Locate the hover marker on the published route, including curved segments.
            distances = np.r_[0., np.cumsum(np.hypot(np.diff(path_x) * cos(radians(my)), np.diff(path_y)))]
            mx, my = (np.interp(distances[-1] / 2, distances, axis) for axis in (path_x, path_y))
        else:
            xs.extend((xa, mx, xb, None))
            ys.extend((ya, my, yb, None))
        mids_x.append(mx)
        mids_y.append(my)
        if row.get("AC thermal status") == "Overloaded" and pd.notna(row.get("AC loading (%)")):
            overload_x.append(mx)
            overload_y.append(my)
            overload_labels.append(f"{row['AC loading (%)']:.1f}%")
        if not geographic and len(nodes) <= 100 and "transformer" in str(row["kind"]).lower():
            transformer_x.append(mx)
            transformer_y.append(my)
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
    if transformer_x:
        fig.add_trace(go.Scattergl(x=transformer_x, y=transformer_y, mode="markers", name="Transformer location",
                                   marker={"symbol": "diamond", "size": 8, "color": "#f5f8f5",
                                           "line": {"width": 1.5, "color": "#63547c"}}, hoverinfo="skip"))
    if titles:
        fig.add_trace(group(**position(mids_x, mids_y), mode="markers", showlegend=False,
                            marker={"size": 10, "color": "rgba(0,0,0,0.02)"}, text=titles,
                            customdata=branches.branch_id.tolist() if selectable else None,
                            hovertemplate="%{text}<extra></extra>"))
    if overload_labels and labels:
        fig.add_trace(group(**position(overload_x, overload_y), mode="text", name="Branch loading",
                            text=overload_labels, textfont=dict(size=12, color="#963700"), hoverinfo="skip"))
    bus_fields = [k for k in buses.columns if k in screening_fields or k.startswith(("AC ", "GNN voltage"))]
    node_groups = defaultdict(list)
    for row in nodes.to_dict("records"):
        decision = row.get("Screen")
        if row.get("AC status") in AC_BUS_COLORS:
            label = row["AC status"]
            color = AC_BUS_COLORS[label]
        elif decision in DECISIONS:
            label, color = decision, DECISIONS[decision]
        else:
            label = f"{row['nominal_kv']:g} kV"
            color = kv_colors[row["nominal_kv"]]
        node_groups[label, color].append(row)
    for (label, color), members in node_groups.items():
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
        fig.add_trace(group(**position(x, y), mode="markers+text" if labels else "markers",
                            name=label, marker={"color": color, "size": 9 if len(nodes) < 100 else 6},
                            text=[str(r["bus_id"]) for r in members] if labels else None,
                            textposition="top center", customdata=ids, hovertext=info if selectable else None,
                            hovertemplate="%{hovertext}<extra></extra>" if selectable else "%{customdata}<extra></extra>"))
    if center_bus in nodes.index and len(nodes) <= 100:
        center = nodes.loc[center_bus]
        fig.add_trace(group(**position([center[xkey]], [center[ykey]]), mode="markers", name="Focus bus",
                            customdata=[center["equipment_id"]] if selectable else None,
                            marker=({"size": 17, "color": "rgba(36,60,118,0.35)"} if geographic
                                    else {"size": 16, "symbol": "circle-open", "color": "#243c76", "line": {"width": 2}}),
                            hoverinfo="skip"))
    fig.update_layout(height=510, margin=dict(l=4, r=4, t=4, b=2), hovermode="closest",
                      clickmode="event+select" if selectable else "event",
                      legend=dict(orientation="h", yanchor="top", y=-.015), showlegend=True)
    if geographic:
        lon, lat = xy.T
        fig.update_layout(mapbox=dict(style="open-street-map", center={"lon": float(np.mean(lon)), "lat": float(np.mean(lat))},
                                      zoom=_view_zoom(lon, lat)))
    else:
        fig.update_layout(dragmode="pan", xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                          plot_bgcolor="#f5f8f5")
    return fig
