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
    """Inspect learned voltage alerts and verify individual or sampled states against AC."""

    def __init__(self, window: InterconnectionWindow) -> None:
        super().__init__(window.pages, padding=6)
        self.window = window
        self.report: dict | None = None
        self.audit_report: dict | None = None
        self.summary = tk.StringVar(self)
        ttk.Label(self, text="Hourly voltage-violation candidates on monitored buses above 100 kV.",
                  wraplength=900).pack(anchor="w")
        ttk.Label(self, textvariable=self.summary, wraplength=900).pack(anchor="w", pady=4)
        # Let the paged grid shrink before the audit controls and rejection details.
        footer = ttk.Frame(self)
        footer.pack(side="bottom", fill="x")
        self.grid_view = DataGrid(self, height=6)
        self.grid_view.pack(fill="both", expand=True)
        self.selection_text = tk.StringVar(self)
        identifiers = ttk.Frame(footer)
        identifiers.pack(fill="x", pady=3)
        ttk.Label(identifiers, text="Predicted voltage alert bus IDs").pack(side="left")
        ttk.Entry(identifiers, textvariable=self.selection_text, state="readonly").pack(
            side="left", fill="x", expand=True, padx=5)
        self.grid_view.tree.bind("<<TreeviewSelect>>", self.select_state)
        actions = ttk.Frame(footer)
        actions.pack(fill="x", pady=3)
        self.open_ac = window.button(actions, "Verify selected state with AC", self.confirm)
        self.save = window.button(actions, "Export GNN screening JSON…", self.export)
        sampling = ttk.Frame(footer)
        sampling.pack(fill="x", pady=3)
        self.sample_hours = tk.StringVar(self)
        self.seed = tk.StringVar(self, value="2026")
        for title, var in (("Sample hours", self.sample_hours), ("Seed", self.seed)):
            ttk.Label(sampling, text=title).pack(side="left")
            ttk.Entry(sampling, textvariable=var, width=7).pack(side="left", padx=(3, 8))
        self.verify_sample = window.button(sampling, "Verify sample with AC", self.audit)
        self.save_sample = window.button(sampling, "Export sample JSON…", self.export_audit)
        self.audit_summary = tk.StringVar(self)
        ttk.Label(footer, textvariable=self.audit_summary, wraplength=900).pack(anchor="w")
        for var in (self.sample_hours, self.seed):
            var.trace_add("write", self._clear_audit)
        self.clear()

    def _clear_audit(self, *_: object) -> None:
        self.audit_report = None
        self.audit_summary.set("")
        self.save_sample.state(["disabled"])

    def clear(self) -> None:
        """Invalidate model-only candidate rows without changing the AC case."""
        self.report = None
        self.selection_text.set("")
        self.summary.set("Run a voltage GNN screen on the current profile.")
        self.grid_view.fill(pd.DataFrame(), {})
        self.open_ac.state(["disabled"])
        self.save.state(["disabled"])
        self.verify_sample.state(["disabled"])
        self._clear_audit()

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
        self._check_inputs(report)
        self.report = report
        summary = report["summary"]
        self.sample_hours.set(str(min(12, summary["hours"])))
        self.verify_sample.state(["!disabled"])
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

    def _check_inputs(self, screen: dict) -> None:
        inputs = self.window.study_inputs()
        if any(screen["metadata"][key] != value for key, value in inputs.items()):
            self.clear()
            raise ValueError("The study inputs changed. Screen the current profile again.")

    def audit(self) -> None:
        """Verify a seeded sample of hours on every topology in the current screen."""
        from .aeg_interconnection_audit import audit_voltage_timeline

        screen = self.report
        self._clear_audit()
        if screen is None:
            raise ValueError("Run the voltage GNN screen before sampling hours for AC verification.")
        self._check_inputs(screen)
        settings = (self.sample_hours.get(), self.seed.get())
        try:
            hours, seed = map(int, settings)
        except ValueError as exc:
            raise ValueError("Enter whole numbers for the sample hours and random seed.") from exc

        def done(result: dict) -> None:
            if self.report is not screen or settings != (self.sample_hours.get(), self.seed.get()):
                return
            self._check_inputs(screen)
            summary = result["summary"]
            scores = []
            for key, label in (("precision", "precision"), ("recall", "recall"), ("violation_f1", "violation F1")):
                value = "undefined" if summary[key] is None else f"{summary[key]:.3f}"
                scores.append(f"{label} {value}")
            prior = summary["intact_prior"]["violation_f1"]
            baseline_f1 = "undefined" if prior is None else f"{prior:.3f}"
            text = (
                f"Sampled {summary['sampled_hours']:,} of {screen['summary']['hours']:,} hours. "
                f"AC accepted {summary['accepted_states']:,} of {summary['attempted_states']:,} states "
                f"and rejected {summary['rejected_states']:,}. All states accepted in "
                f"{summary['fully_accepted_hours']:,} sampled hours. Across {summary['assessed_bus_states']:,} "
                f"assessed bus-states, {summary['detected']:,} violations detected, "
                f"{summary['false_alerts']:,} false alerts, {summary['missed']:,} missed. "
                f"Sample {' · '.join(scores)}. Intact-prior baseline F1 {baseline_f1}.")
            rejected = next((row for row in result["rows"] if row["status"] == "rejected"), None)
            if rejected:
                text += (f"\nFirst rejection · hour {rejected['hour']} · {rejected['outage'] or 'Intact'} · "
                         f"{rejected['reason']}")
            self.audit_summary.set(text)
            self.audit_report = result
            self.save_sample.state(["!disabled"])

        self.window.app.work(
            lambda progress: audit_voltage_timeline(self.window.ws, screen, sample_hours=hours,
                                                    seed=seed, progress=progress),
            done, "Verifying sampled voltage predictions with AC", self.window, track_progress=True,
        )

    def export_audit(self) -> None:
        """Save the sampled comparison including each state and its AC coverage."""
        if self.report is None or self.audit_report is None:
            raise ValueError("Verify the current sample with AC before saving it.")
        self._check_inputs(self.report)
        data = json.dumps(self.audit_report, indent=2, allow_nan=False).encode()
        self.window.app.write_output(data, ".json", self.window)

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
        selected = self.grid_view.selected()
        if self.report is None or selected is None:
            raise ValueError("Select a screened hourly state for AC verification.")
        self._check_inputs(self.report)
        hour = int(selected.hour)
        outage = None if pd.isna(selected.outage) else str(selected.outage)
        row = dict(hour=hour, outage=outage, requested_mw=float(selected.requested_mw),
                   background_factor=self.window.profile[hour-1]["background_factor"])
        focus = f"bus:{int(selected.highest_score_bus_id)}" if pd.notna(selected.highest_score_bus_id) else None
        meta = self.report["metadata"]
        candidate = dict(source_profile_hour=hour, selected_outage=outage, profile_hours=len(meta["profile"]),
                         selected_input=meta["profile"][hour - 1].copy(), dispatch=meta["dispatch"],
                         schedule_sha256=selected.get("schedule_sha256"),
                         checkpoint_sha256=meta["checkpoint_sha256"], screen_started_utc=meta["started_utc"],
                         cutoff=meta["cutoff"], alert_buses=list(self.report["alert_bus_sets"][int(selected.alert_set)]))
        self.window.solve_snapshot(row, focus=focus, candidate=candidate)

    def export(self) -> None:
        """Write a new, separately identified GNN screening report."""
        if self.report is None:
            raise ValueError("Run the voltage GNN screen before saving predictions.")
        self._check_inputs(self.report)
        data = json.dumps(self.report, indent=2, allow_nan=False).encode()
        self.window.app.write_output(data, ".json", self.window)
