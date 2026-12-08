"""Geographic drawing colors from the portfolio's North American Public Grid Atlas."""
from __future__ import annotations

import os

import numpy as np


# The basemap shows place names. All displayed electrical equipment comes from the open case.
BASEMAP_STYLE = os.environ.get("AEGLAB_ATLAS_BASEMAP", "https://tiles.openfreemap.org/styles/dark")
PUBLIC_ATLAS_URL = "https://amirexirpe.com/grid-atlas.html"
NAVY = "#071823"
INK = "#e8f4f2"
TEAL = "#25c6ad"
GOLD = "#f5b942"
OVERLOAD = "#ff904e"
GNN_ALERT = "#d396ff"
BUS_COLORS = {
    "Low": "#65adff", "High": "#ff777a", "In range": TEAL, "Outside kV scope": "#79929b",
    "Out of service": "#9a9d9e", "Unsupplied": "#bc9adb", "Unavailable": "#96a3ae",
}


def atlas_viewport(lon: np.ndarray, lat: np.ndarray) -> dict:
    """Fit the actual station bounds in the usable chart area using Web Mercator coordinates."""
    x = np.deg2rad(lon)
    y = np.arcsinh(np.tan(np.deg2rad(np.clip(lat, -85, 85))))
    scale = min(355 / max(np.ptp(x), 1e-8), 370 / max(np.ptp(y), 1e-8))
    center = dict(lon=np.rad2deg((x.min() + x.max()) / 2),
                  lat=np.rad2deg(np.arctan(np.sinh((y.min() + y.max()) / 2))))
    return dict(center=center, zoom=np.clip(np.log2(2 * np.pi * scale / 512), 0, 15))
