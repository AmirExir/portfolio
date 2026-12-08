"""Offline geographic drawing of an hourly AC snapshot using source bus coordinates."""
from __future__ import annotations

from collections.abc import Callable
from math import cos, radians
import tkinter as tk

import numpy as np
import pandas as pd

from .aeg_workspace import Workspace
from .network_drawing import AC_BUS_COLORS


class HourAtlas(tk.Canvas):
    """Show the source network and its solved violations with local pan and zoom."""

    def __init__(self, parent: tk.Misc, inspect: Callable[[str], None]) -> None:
        super().__init__(parent, background="#f4f8f9", highlightthickness=0, borderwidth=0)
        self.inspect = inspect
        self.buses = pd.DataFrame()
        self.branches = pd.DataFrame()
        self.project_bus: int | None = None
        self.magnification = 1.0
        self.bind("<ButtonPress-1>", lambda e: self.scan_mark(e.x, e.y))
        self.bind("<B1-Motion>", lambda e: self.scan_dragto(e.x, e.y, gain=1))
        self.bind("<Double-Button-1>", self.identify)
        self.bind("<Configure>", lambda _: self.fit())

    def set_view(self, view: Workspace, project_bus: int) -> None:
        """Attach a solved snapshot and check that every bus has a geographic location."""
        buses, branches = view.diagram(bus_ids=frozenset(map(int, view.case.buses.bus_id)))
        if not np.isfinite(buses[["lon", "lat"]].to_numpy(dtype=float)).all():
            raise ValueError("The case must supply coordinates for all buses to draw the atlas.")
        self.buses, self.branches, self.project_bus = buses, branches, project_bus
        self.fit()

    def clear(self) -> None:
        self.buses = pd.DataFrame()
        self.branches = pd.DataFrame()
        self.project_bus = None
        self.delete("all")

    def zoom(self, factor: float) -> None:
        """Zoom around the current viewport center, including after a pan."""
        if self.buses.empty or not 0.5 <= self.magnification * factor <= 32:
            return
        self.scale("all", self.canvasx(self.winfo_width() / 2), self.canvasy(self.winfo_height() / 2), factor, factor)
        self.magnification *= factor
        self.configure(scrollregion=self.bbox("all"))

    def identify(self, _: tk.Event) -> None:
        for tag in self.gettags("current"):
            if tag.startswith("uid="):
                self.inspect(tag[4:])
                break

    def fit(self) -> None:
        """Fit longitude/latitude with an equirectangular projection at mean latitude."""
        self.delete("all")
        self.magnification = 1.0
        if self.buses.empty:
            return
        width, height = max(100, self.winfo_width()), max(100, self.winfo_height())
        west, east = self.buses.lon.min(), self.buses.lon.max()
        south, north = self.buses.lat.min(), self.buses.lat.max()
        middle_lon, middle_lat = (west + east) / 2, (south + north) / 2
        x_factor = max(.01, cos(radians(middle_lat)))
        scale = min((width - 40) / max((east - west) * x_factor, .0001), (height - 40) / max(north - south, .0001))

        def point(lon: float, lat: float) -> tuple[float, float]:
            return (width / 2 + (lon - middle_lon) * x_factor * scale,
                    height / 2 - (lat - middle_lat) * scale)

        by_bus = {int(r.bus_id): point(r.lon, r.lat) for r in self.buses.itertuples()}
        for row in self.branches.to_dict("records"):
            route = row.get("route_lonlat")
            if isinstance(route, (list, tuple, np.ndarray)) and len(route) >= 2:
                path = [point(lon, lat) for lon, lat in route]
            else:
                path = [by_bus[row["from_bus"]], by_bus[row["to_bus"]]]
            overloaded = row.get("AC thermal status") == "Overloaded"
            active = row["in_service"]
            color = "#c04824" if overloaded else "#789299" if active else "#959fa3"
            tag = "overload" if overloaded else "circuit"
            self.create_line(*path, fill=color, width=3 if overloaded else 1,
                             dash=() if active else (3, 2), tags=("uid=" + row["branch_id"], tag))
        self.tag_raise("overload")
        for row in self.buses.to_dict("records"):
            uid, bus, status = row["equipment_id"], row["bus_id"], row["AC status"]
            x, y = by_bus[bus]
            warning = status in ("High", "Low", "Unsupplied")
            radius = 4 if warning else 2
            self.create_oval(x-radius, y-radius, x+radius, y+radius, fill=AC_BUS_COLORS.get(status, "#828d93"),
                             outline="", tags=("uid=" + uid, "violation" if warning else "bus"))
        self.tag_raise("violation")
        if self.project_bus in by_bus:
            x, y = by_bus[self.project_bus]
            self.create_oval(x-6, y-6, x+6, y+6, width=2, outline="#222831",
                             tags=(f"uid=bus:{self.project_bus}", "project"))
        self.configure(scrollregion=(0, 0, width, height))
        self.xview_moveto(0)
        self.yview_moveto(0)
