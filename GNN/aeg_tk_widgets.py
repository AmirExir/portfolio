"""Native equipment tables, one-line drawing and working-property editor."""

from __future__ import annotations

import math
import tkinter as tk
from collections import defaultdict
from collections.abc import Callable
from tkinter import messagebox, ttk

import pandas as pd

from .aeg_workspace import Workspace


def display(value: object) -> str:
    """Format a scalar for a grid without substituting zero for missing data."""
    if pd.isna(value):
        return ""
    return f"{value:.5g}" if isinstance(value, float) else str(value)


class DataGrid(ttk.Frame):
    """Scrollable, paged DataFrame view retaining the source identity of each row."""

    def __init__(self, parent: tk.Misc, height: int = 10) -> None:
        super().__init__(parent)
        self.tree = ttk.Treeview(self, show="headings", height=height, selectmode="browse")
        self.tree.grid(row=0, column=0, sticky="nsew")
        for axis, row, col, sticky in (("y", 0, 1, "ns"), ("x", 1, 0, "ew")):
            bar = ttk.Scrollbar(
                self,
                orient="vertical" if axis == "y" else "horizontal",
                command=getattr(self.tree, axis + "view"),
            )
            bar.grid(row=row, column=col, sticky=sticky)
            self.tree.configure(**{axis + "scrollcommand": bar.set})
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        nav = ttk.Frame(self)
        nav.grid(row=2, column=0, sticky="ew")
        self.label = ttk.Label(nav)
        self.label.pack(side="left")
        self.back = ttk.Button(nav, text="‹", width=3, command=lambda: self.page(-1))
        self.next = ttk.Button(nav, text="›", width=3, command=lambda: self.page(1))
        self.next.pack(side="right")
        self.back.pack(side="right")
        self.data = pd.DataFrame()
        self.pos = 0

    def fill(self, data: pd.DataFrame, columns: dict[str, str]) -> None:
        """Display the named columns of a new table from its first page."""
        self.data = data
        self.cols = [c for c in columns if c in data]
        self.tree.configure(columns=self.cols)
        for col in self.cols:
            self.tree.heading(col, text=columns[col])
            self.tree.column(
                col, width=min(230, max(95, len(columns[col]) * 9)), minwidth=75, stretch=False, anchor="w"
            )
        self.pos = 0
        self.page(0)

    def page(self, direction: int) -> None:
        """Move through the entire table in pages of 150 rows."""
        self.pos = min(max(0, (len(self.data) - 1) // 150), max(0, self.pos + direction))
        self.tree.delete(*self.tree.get_children())
        begin = self.pos * 150
        rows = self.data.iloc[begin : begin + 150]
        for n, row in enumerate(rows[self.cols].itertuples(index=False, name=None), begin):
            self.tree.insert("", "end", iid=str(n), values=[display(v) for v in row])
        self.label.configure(
            text=f"{begin + 1}–{begin + len(rows)} of {len(self.data):,}" if len(rows) else "0 records"
        )
        self.back.state(["!disabled" if begin else "disabled"])
        self.next.state(["!disabled" if begin + 150 < len(self.data) else "disabled"])

    def selected(self) -> pd.Series | None:
        """Return the selected source row from the full table."""
        selection = self.tree.selection()
        return self.data.iloc[int(selection[0])] if selection else None


class OneLine(tk.Canvas):
    """Source-keyed schematic with selectable symbols for equipment and parallel circuits."""

    def __init__(self, parent: tk.Misc, edit: Callable[[str], None]) -> None:
        super().__init__(parent, background="#f4f8f9", highlightthickness=0, height=380)
        self.edit = edit
        self.meters = {
            key: tk.BooleanVar(self, value=key in ("Voltage pu", "Thermal %"))
            for key in ("Voltage pu", "Thermal %", "From MW", "From Mvar")
        }
        self.bind("<Double-Button-1>", self._open)

    def _open(self, event: tk.Event) -> None:
        tags = self.gettags("current")
        for tag in tags:
            if tag.startswith("uid="):
                self.edit(tag[4:])
                return

    def draw(self, ws: Workspace) -> None:
        """Project source schematic coordinates and color available AC observations."""
        self.delete("all")
        buses, branches = ws.diagram()
        if len(buses) > 600:
            self.create_text(
                18, 30, anchor="w", text="Select an equipment row and choose Bus view to draw a neighborhood."
            )
            return
        width, height = max(350, self.winfo_width()), max(290, self.winfo_height())
        left, right = buses.x.min(), buses.x.max()
        low, high = buses.y.min(), buses.y.max()
        xy = {}
        labels = len(buses) <= 35
        for bus in buses.itertuples():
            x = 0.5 if right == left else (bus.x - left) / (right - left)
            y = 0.5 if high == low else (bus.y - low) / (high - low)
            xy[bus.bus_id] = (70 + x * (width - 140), 75 + y * (height - 160))
        pairs = defaultdict(list)
        for row in branches.to_dict("records"):
            pairs[tuple(sorted((row["from_bus"], row["to_bus"])))].append(row)
        for (a, b), group in pairs.items():
            xa, ya = xy[a]
            xb, yb = xy[b]
            length = max(1.0, math.hypot(xb - xa, yb - ya))
            for i, row in enumerate(group):
                uid = str(row["branch_id"])
                offset = 30 * (i - (len(group) - 1) / 2)
                xm = (xa + xb) / 2 - (yb - ya) / length * offset
                ym = (ya + yb) / 2 + (xb - xa) / length * offset
                active = row["in_service"]
                thermal = row.get("AC thermal status") == "Overloaded"
                color = "#c04824" if thermal else "#47717f" if active else "#a9aeb0"
                tags = ("uid=" + uid,)
                self.create_line(
                    xa,
                    ya,
                    xm,
                    ym,
                    xb,
                    yb,
                    smooth=True,
                    fill=color,
                    width=3,
                    dash=() if active else (5, 4),
                    tags=tags,
                )
                if labels:
                    readings = []
                    for check, column, unit in (
                        ("Thermal %", "AC loading (%)", "%"),
                        ("From MW", "AC from (MW)", " MW"),
                        ("From Mvar", "AC from (Mvar)", " Mvar"),
                    ):
                        if self.meters[check].get() and pd.notna(row.get(column)):
                            readings.append(f"{row[column]:.1f}{unit}")
                    label_y = ym + 11 if offset > 0 else ym - 11
                    self.create_text(xm, label_y, text=" · ".join(readings), fill=color, tags=tags)
        devices = ws.working_equipment()
        if ws.report and ws.report["outage"]:
            devices.loc[devices.equipment_id.eq(ws.report["outage"]), "in_service"] = False
        inactive = {"Unsupplied", "Out of service", "Unavailable"}
        dark_buses = set(buses.loc[buses["AC status"].isin(inactive), "bus_id"])
        between_buses = devices.pp_table.eq("switch") & devices.to_bus.notna() & devices.from_bus.notna()
        for switch in devices[
            between_buses & devices.to_bus.isin(xy) & devices.from_bus.isin(xy)
        ].itertuples():
            xa, ya = xy[switch.from_bus]
            xb, yb = xy[switch.to_bus]
            mx, my = (xa + xb) / 2, (ya + yb) / 2
            closed = switch.in_service
            color = "#9a9fa0" if switch.from_bus in dark_buses or switch.to_bus in dark_buses else "#537c77"
            tag = ("uid=" + switch.equipment_id,)
            self.create_line(xa, ya, xb, yb, width=2, fill=color, dash=() if closed else (5, 4), tags=tag)
            self.create_rectangle(
                mx - 4,
                my - 4,
                mx + 4,
                my + 4,
                outline="#475c65",
                fill=color if closed else "white",
                tags=tag,
            )
        if labels:
            devices = devices[~between_buses]
            devices = devices[
                devices.bus_id.isin(xy) & ~devices.pp_table.isin(["bus", "line", "impedance", "trafo"])
            ]
            for bus_id, group in devices.groupby("bus_id"):
                x, y = xy[bus_id]
                for n, row in enumerate(group.itertuples()):
                    dx = (n % 5 - (min(len(group), 5) - 1) / 2) * 17
                    px, py = x + dx, y - 25 - int(n / 5) * 17
                    tag = ("uid=" + row.equipment_id,)
                    color = "#176c63" if row.in_service and bus_id not in dark_buses else "#9a9fa0"
                    self.create_line(x, y, px, py, fill=color, tags=tag)
                    if row.pp_table == "load":
                        self.create_polygon(
                            px - 5, py - 3, px + 5, py - 3, px, py + 5, fill="white", outline=color, tags=tag
                        )
                    elif row.pp_table in ("gen", "sgen", "ext_grid"):
                        self.create_oval(
                            px - 5, py - 5, px + 5, py + 5, fill="white", outline=color, width=2, tags=tag
                        )
                    else:
                        self.create_rectangle(
                            px - 4, py - 4, px + 4, py + 4, fill="white", outline=color, tags=tag
                        )
        for row in buses.to_dict("records"):
            key = row["bus_id"]
            x, y = xy[key]
            status = row["AC status"]
            color = {"Low": "#2865ab", "High": "#bd3a43", "Unsupplied": "#734e91",
                     "Out of service": "#73797f", "Unavailable": "#747b80"}.get(status, "#175b56")
            tags = ("uid=" + row["equipment_id"],)
            self.create_line(x - 9, y, x + 9, y, fill=color, width=6, tags=tags)
            if labels:
                value = row.get("AC voltage (pu)")
                reading = ""
                if status in inactive:
                    reading = f" · {status}"
                elif self.meters["Voltage pu"].get() and pd.notna(value):
                    reading = f" · {value:.3f} pu"
                self.create_text(x, y + 14, text=f"{key}{reading}", fill=color, tags=tags)
        self.create_text(
            12,
            12,
            anchor="nw",
            fill="#4d6470",
            text=f"{len(buses)} buses · {len(branches)} circuits · {ws.selected_report or 'Unsolved'}",
        )


def edit_properties(parent: tk.Misc, ws: Workspace, uid: str, changed: Callable[[], None]) -> tk.Toplevel:
    """Inspect source identities and apply independent equipment inputs as one transaction."""
    from .aeg_parameters import PROPERTY_LABELS, load_q_from_pf

    source = ws.working_equipment(include_readings=True).set_index("equipment_id").loc[uid]
    values = ws.property_values(uid)
    window = tk.Toplevel(parent)
    window.title(f"{uid} · Equipment properties")
    window.transient(parent)
    box = ttk.Frame(window, padding=15)
    box.pack(fill="both", expand=True)
    ttk.Label(box, text=f"{source['kind']}   {uid}", font=("TkDefaultFont", 14, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w"
    )
    location = [
        f"{label} {display(source.get(field))}"
        for field, label in (
            ("bus_id", "Bus"),
            ("from_bus", "From bus"),
            ("to_bus", "To bus"),
            ("source_device_id", "Source ID"),
        )
        if pd.notna(source.get(field))
    ]
    ttk.Label(box, text=" · ".join(location)).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 10))
    controls = {}
    entries = {}
    for n, (key, value) in enumerate(values.items(), 2):
        if key == "in_service":
            continue
        ttk.Label(box, text=PROPERTY_LABELS.get(key, "Name" if key == "name" else key)).grid(
            row=n, column=0, sticky="w"
        )
        var = tk.StringVar(window, value="" if value is None else str(value))
        entry = ttk.Entry(box, textvariable=var, width=28)
        entry.grid(row=n, column=1, sticky="ew", pady=2)
        entries[key] = entry
        controls[key] = var
    n = 2 + len(values)
    service = tk.BooleanVar(window, value=values["in_service"])
    ttk.Checkbutton(box, text="In service / switch closed", variable=service).grid(
        row=n, column=0, columnspan=2, sticky="w"
    )
    mode = tk.StringVar(window, value="Mvar")
    pf = tk.StringVar(window)
    direction = tk.StringVar(window, value="lagging")
    if source["pp_table"] == "load" and "q_mvar" in controls:
        p, q = float(values["p_mw"]), float(values["q_mvar"])
        if p > 0:
            pf.set(format(p / math.hypot(p, q), ".12g"))
            direction.set("leading" if q < 0 else "lagging")
        mode.trace_add(
            "write",
            lambda *_: entries["q_mvar"].state(["disabled" if mode.get() == "Power factor" else "!disabled"]),
        )
        n += 1
        ttk.Label(box, text="Reactive input").grid(row=n, column=0, sticky="w")
        ttk.Combobox(
            box, textvariable=mode, values=("Mvar", "Power factor"), width=17, state="readonly"
        ).grid(row=n, column=1, sticky="w")
        n += 1
        ttk.Label(box, text="Power factor (0–1]").grid(row=n, column=0, sticky="w")
        ttk.Entry(box, textvariable=pf, width=9).grid(row=n, column=1, sticky="w")
        ttk.Combobox(
            box, textvariable=direction, values=("lagging", "leading"), width=9, state="readonly"
        ).grid(row=n, column=1, sticky="e")
    source_fields = (
        ("nominal_kv", "Base kV"),
        ("rating_mva", "Source rating (MVA)"),
        ("rating_ka", "Source rating (kA)"),
        ("solved_p_mw", "Solved injection (MW)"),
        ("solved_q_mvar", "Solved injection (Mvar)"),
    )
    observations = [
        f"{label}   {display(source.get(key))}" for key, label in source_fields if pd.notna(source.get(key))
    ]
    for detail in observations:
        n += 1
        ttk.Label(box, text=detail).grid(row=n, column=0, columnspan=2, sticky="w")

    def apply() -> None:
        try:
            numeric = {}
            for k, v in controls.items():
                if k == "name" or (k == "q_mvar" and mode.get() == "Power factor"):
                    continue
                raw = v.get().strip()
                val = float(raw) if raw else None
                if val != values[k]:
                    numeric[k] = val
            if mode.get() == "Power factor":
                numeric["q_mvar"] = load_q_from_pf(
                    float(controls["p_mw"].get()), float(pf.get()), direction.get()
                )
            ws.update_properties(
                uid, name=controls["name"].get(), in_service=service.get(), values=numeric or None
            )
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Equipment properties", str(exc), parent=window)
            return
        window.destroy()
        changed()

    actions = ttk.Frame(box)
    actions.grid(row=n + 1, column=0, columnspan=2, sticky="e", pady=(10, 0))
    ttk.Button(actions, text="Cancel", command=window.destroy).pack(side="left", padx=4)
    ttk.Button(actions, text="Apply to working case", command=apply).pack(side="left")
    window.grab_set()
    return window
