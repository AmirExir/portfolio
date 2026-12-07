"""Visual comparisons for saved benchmark counts and a verified operating point."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def alarm_rates(table: pd.DataFrame, label_column: str) -> go.Figure:
    """Compare recall and precision with the contributing AC alarm counts on hover."""
    fig = go.Figure()
    counts = table[["True positives", "False positives", "False negatives"]].to_numpy()
    for metric, color, denominator in (("Recall", "#287D82", "False negatives"), ("Precision", "#CA7536", "False positives")):
        total = table["True positives"] + table[denominator]
        rates = table["True positives"].div(total.where(total > 0))
        fig.add_bar(
            name=metric, x=rates.tolist(), y=table[label_column].tolist(), orientation="h",
            marker_color=color, customdata=counts,
            hovertemplate=("%{y}<br>" + metric + " %{x:.1%}<br>Detected %{customdata[0]:,}"
                           "<br>False alerts %{customdata[1]:,}<br>Missed %{customdata[2]:,}<extra></extra>"),
        )
    fig.update_layout(
        barmode="group", height=max(215, 90 + 59 * len(table)), margin=dict(t=8, b=8, l=0, r=12),
        xaxis=dict(range=[0, 1], tickformat=".0%", title="Share of actual violations or issued alerts"),
        yaxis=dict(autorange="reversed", type="category", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def _decision_groups(rows: pd.DataFrame) -> tuple:
    actual = rows["ac_violation"].to_numpy(dtype=bool)
    predicted = rows["point_violation"].to_numpy(dtype=bool)
    return (("In range", ~actual & ~predicted, "#8596a4", "circle"),
            ("Detected", actual & predicted, "#287D82", "diamond"),
            ("False alert", ~actual & predicted, "#CA7536", "triangle-up"),
            ("Missed", actual & ~predicted, "#AF3344", "x"))


def verified_feeder_plot(rows: pd.DataFrame, mode: str, *, limits: tuple[float, ...] | None = None) -> go.Figure:
    """Compare each GNN estimate with the same equipment's independent AC reference."""
    if mode == "voltage":
        metric, label, defaults = "vm_pu", "voltage (pu)", (0.95, 1.05)
    elif mode == "thermal":
        metric, label, defaults = "loading_percent", "loading (% rated current)", (100.0,)
    else:
        raise ValueError("Choose voltage or thermal for the feeder comparison.")
    limits = defaults if limits is None else limits
    actual = rows[f"ac_{metric}"].to_numpy(dtype=float)
    predicted = rows[f"predicted_{metric}"].to_numpy(dtype=float)
    if not len(actual) or not np.isfinite([actual, predicted]).all():
        raise ValueError("Both AC and predicted equipment values must be complete and finite.")
    fig = go.Figure()
    for legend, mask, color, symbol in _decision_groups(rows):
        if mask.any():
            fig.add_scatter(
                x=actual[mask], y=predicted[mask], mode="markers", name=legend,
                text=rows.loc[mask, "entity_id"].astype(str), marker=dict(color=color, symbol=symbol, size=8),
                hovertemplate="%{text}<br>AC %{x:.5g}<br>GNN %{y:.5g}<extra>%{fullData.name}</extra>",
            )
    lo = min(actual.min(), predicted.min(), *limits)
    hi = max(actual.max(), predicted.max(), *limits)
    pad = max(0.04 * (hi - lo), 1e-6)
    domain = [lo - pad, hi + pad]
    fig.add_shape(type="line", x0=domain[0], y0=domain[0], x1=domain[1], y1=domain[1],
                  layer="below", line=dict(width=1, dash="dash", color="#8596a4"))
    for limit in limits:
        fig.add_vline(x=limit, line_width=1, line_dash="dot", line_color="#888")
        fig.add_hline(y=limit, line_width=1, line_dash="dot", line_color="#888")
    fig.update_layout(
        height=365, margin=dict(l=0, r=10, b=8, t=10),
        xaxis=dict(title=f"AC {label}", range=domain), yaxis=dict(title=f"GNN {label}", range=domain),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def source_feeder_layout(case: str, source_hash: str) -> tuple[pd.DataFrame, list, list]:
    """Read bus coordinates and the same through-connected branches used by the screen."""
    from .public_feeder import load_public_feeder
    feeder = load_public_feeder(case)
    if feeder.source_hash != source_hash:
        raise ValueError("The layout and screened case have different source fingerprints.")
    geometries = [json.loads(g) for g in feeder.net.bus.loc[feeder.grid.bus_ids, "geo"]]
    if any(g["type"] != "Point" for g in geometries):
        raise ValueError("The source does not provide point coordinates for every bus.")
    xy = np.asarray([g["coordinates"] for g in geometries], dtype=float)
    if xy.shape != (len(geometries), 2) or not np.isfinite(xy).all():
        raise ValueError("Some source bus coordinates are missing or nonfinite.")
    nodes = pd.DataFrame(xy, index=feeder.entity_ids["voltage"], columns=["x", "y"])
    ends = np.stack((feeder.grid.start, feeder.grid.end), axis=1)
    segments = np.full((len(ends), 3, 2), np.nan)
    segments[:, :2, :] = xy[ends]
    return nodes, segments[:, :, 0].ravel().tolist(), segments[:, :, 1].ravel().tolist()


def feeder_voltage_map(rows: pd.DataFrame, layout: tuple[pd.DataFrame, list, list]) -> go.Figure:
    """Plot verified bus decisions at source coordinates and match predictions by bus ID."""
    nodes, line_x, line_y = layout
    if rows["entity_id"].duplicated().any() or set(rows["entity_id"]) != set(nodes.index):
        raise ValueError("The screened bus identities differ from the source layout.")
    xy = nodes.loc[rows["entity_id"]]
    fig = go.Figure()
    fig.add_scatter(x=line_x, y=line_y, mode="lines", line=dict(width=1, color="#82919a"),
                    hoverinfo="skip", showlegend=False)
    for name, mask, color, symbol in _decision_groups(rows):
        if mask.any():
            fig.add_scatter(
                x=xy["x"].to_numpy()[mask], y=xy["y"].to_numpy()[mask], mode="markers", name=name,
                text=rows.loc[mask, "entity_id"].astype(str),
                customdata=rows.loc[mask, ["ac_vm_pu", "predicted_vm_pu"]].to_numpy(),
                marker=dict(color=color, symbol=symbol, size=7 if name == "In range" else 10),
                hovertemplate=("%{text}<br>AC %{customdata[0]:.5f} pu<br>GNN %{customdata[1]:.5f} pu"
                               "<extra>%{fullData.name}</extra>"))
    fig.update_layout(height=420, xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      legend=dict(orientation="h", y=1.04), margin=dict(l=4, r=4, t=4, b=5))
    return fig
