"""Native fast voltage screening of hourly synthetic Texas input states."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

import pandas as pd

from .aeg_tk_widgets import DataGrid

if TYPE_CHECKING:
    from .aeg_tk_interconnection import InterconnectionWindow


class GnnTimeline(ttk.Frame):
    """Rank learned voltage candidates and open one for an independent AC solution."""

    def __init__(self, window: InterconnectionWindow) -> None:
        super().__init__(window.pages, padding=6)
        self.window = window
        self.report: dict | None = None
        self.summary = tk.StringVar(self)
        ttk.Label(self, text="Hourly voltage-violation candidates on monitored buses above 100 kV. "
                             "AC power flow verifies the selected state.", wraplength=900).pack(anchor="w")
        ttk.Label(self, textvariable=self.summary, wraplength=900).pack(anchor="w", pady=4)
        self.grid_view = DataGrid(self)
        self.grid_view.pack(fill="both", expand=True)
        self.selection_text = tk.StringVar(self)
        identifiers = ttk.Frame(self)
        identifiers.pack(fill="x", pady=3)
        ttk.Label(identifiers, text="Predicted voltage alert bus IDs").pack(side="left")
        ttk.Entry(identifiers, textvariable=self.selection_text, state="readonly").pack(
            side="left", fill="x", expand=True, padx=5)
        self.grid_view.tree.bind("<<TreeviewSelect>>", self.select_state)
        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=3)
        self.open_ac = window.button(actions, "Verify selected state with AC", self.confirm)
        self.save = window.button(actions, "Export GNN screening JSON…", self.export)
        self.clear()

    def clear(self) -> None:
        """Invalidate model-only candidate rows without changing the AC case."""
        self.report = None
        self.selection_text.set("")
        self.summary.set("Run a voltage GNN screen on the current profile.")
        self.grid_view.fill(pd.DataFrame(), {})
        self.open_ac.state(["disabled"])
        self.save.state(["disabled"])

    def start(self) -> None:
        """Choose a device and run this profile before any AC study."""
        from .aeg_interconnection_timeline import screen_voltage_timeline

        inputs = self.window.study_inputs()

        def run(device: str) -> None:
            self.clear()
            self.window.app.work(
                lambda progress: screen_voltage_timeline(self.window.ws, **inputs, device=device, progress=progress),
                self.show, "Screening hourly voltage with GNN", self.window, track_progress=True,
            )

        self.window.choose_device("Run voltage GNN screen", run)

    def show(self, report: dict) -> None:
        """Present model scores and rank candidates for an equipment-level AC check."""
        self.window.check_case()
        self.report = report
        summary = report["summary"]
        self.summary.set(f"{summary['device']} · {summary['hours']:,} hours · {summary['scored_states']:,} states · "
                         f"{summary['states_with_alerts']:,} states with predicted voltage violations. "
                         "Ranked by alert count and highest score.")
        rows = pd.DataFrame(report["rows"]).sort_values(["alert_buses", "highest_score"], ascending=False, kind="stable")
        rows["network"] = rows.outage.fillna("Intact")
        self.grid_view.fill(rows, {"hour": "Hour", "network": "Network state", "requested_mw": "Requested MW",
                                   "alert_buses": "Predicted alert buses", "highest_score": "Highest model score",
                                   "highest_score_bus_id": "Highest score bus"})
        self.window.pages.select(self)
        self.open_ac.state(["!disabled"])
        self.save.state(["!disabled"])
        self.grid_view.tree.selection_set("0")
        self.select_state()

    def select_state(self, *_: object) -> None:
        """Expose every predicted alert's source bus ID for the selected operating state."""
        selected = self.grid_view.selected()
        if self.report is None or selected is None:
            self.selection_text.set("")
            return
        ids = self.report["alert_bus_sets"][int(selected.alert_set)]
        self.selection_text.set(", ".join(map(str, ids)) if ids else "No bus crossed the voltage alert threshold.")

    def confirm(self) -> None:
        """Rebuild and solve the selected original hour and its independent outage."""
        self.window.check_case()
        selected = self.grid_view.selected()
        if self.report is None or selected is None:
            raise ValueError("Select a screened hourly state for AC verification.")
        hour = int(selected.hour)
        outage = None if pd.isna(selected.outage) else str(selected.outage)
        row = dict(hour=hour, outage=outage, requested_mw=float(selected.requested_mw),
                   background_factor=self.window.profile[hour-1]["background_factor"])
        focus = f"bus:{int(selected.highest_score_bus_id)}" if pd.notna(selected.highest_score_bus_id) else None
        alert_buses = frozenset(self.report["alert_bus_sets"][int(selected.alert_set)])
        self.window.solve_snapshot(row, focus=focus, alert_buses=alert_buses)

    def export(self) -> None:
        """Write a new, separately identified GNN screening report."""
        self.window.check_case()
        if self.report is None:
            raise ValueError("Run the voltage GNN screen before saving predictions.")
        data = json.dumps(self.report, indent=2, allow_nan=False).encode()
        self.window.app.write_output(data, ".json", self.window)
