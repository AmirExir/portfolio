"""Native hourly interconnection planning for the open AEGLab working case."""
from __future__ import annotations

import json
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING

import pandas as pd

from .aeg_dispatch import check_schedule, source_limit_message
from .aeg_interconnection import run_interconnection, solve_interconnection_snapshot
from .aeg_interconnection_io import (
    MAX_PROFILE_BYTES, demo_profile, read_profile_csv, report_csv, scenario_costs, storage_requirement,
)
from .aeg_interconnection_options import run_uprate, upratable_branches
from .aeg_tk_atlas import HourAtlas
from .aeg_tk_gnn_timeline import GnnTimeline
from .aeg_tk_studies import bounded_input
from .aeg_tk_widgets import DataGrid, OneLine, display
from .aeg_workspace import Workspace

if TYPE_CHECKING:
    from .aeg_tk import Desktop

STATE_COLUMNS = {
    "hour": "Hour", "network": "Network state", "requested_mw": "Requested MW",
    "baseline_assessment": "Without project", "assessment": "With project",
    "peak_branch_id": "Peak circuit", "peak_loading_percent": "Peak loading (%)",
    "min_bus_id": "Min voltage bus", "min_vm_pu": "Min voltage (pu)",
    "max_bus_id": "Max voltage bus", "max_vm_pu": "Max voltage (pu)",
    "verified_served_mw": "Verified MW", "curtailment_mw": "Reduction MW",
    "new_violation_count": "New violations", "worsened_violation_count": "Worsened",
    "unassessed_energized_branches": "Unrated energized", "unsupplied_buses": "Unsupplied buses",
    "base_status": "Base AC status", "project_status": "Project AC status",
}
CONSTRAINT_COLUMNS = {
    "equipment_id": "Equipment ID", "kind": "Constraint", "unit": "Unit", "limit": "Limit",
    "baseline_value": "Without project", "project_value": "With project", "change": "Change",
}
SCHEDULE_COLUMNS = {
    "hour": "Hour", "requested_mw": "Requested MW", "verified_served_mw": "Verified MW",
    "curtailment_mw": "Reduction MW", "status": "Schedule status",
}


class InterconnectionWindow(tk.Toplevel):
    """Study a project without applying hourly scenarios to the active editor."""

    def __init__(self, app: Desktop) -> None:
        from .aeg_tk import working_state

        super().__init__(app.root)
        self.app, self.ws = app, app.ws
        self.case_state = working_state(self.ws)
        self.title("Interconnection planning · " + self.ws.case.name)
        self.geometry("1120x760")
        self.minsize(730, 530)
        self.transient(app.root)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", lambda: self.bell() if app.running else self.destroy())
        self.report: dict | None = None
        self.upgrade: dict | None = None
        self.cost_result: dict | None = None
        self.checks: dict[tuple[int, str | None], dict] = {}
        self.drawing_ws: Workspace | None = None
        self.drawing_alert_buses: frozenset[int] = frozenset()
        texas = self.ws.case.case_id == "activsg2000"
        self.dispatch = tk.StringVar(self, value="fixed")
        self.profile = [dict(hour=1, background_factor=1., project_fraction=1.)] if texas else demo_profile()
        self.profile_name = tk.StringVar(self)
        self.status = tk.StringVar(self)
        self.selected_info = tk.StringVar(self)
        self.storage = tk.StringVar(self)
        self.upgrade_info = tk.StringVar(self)
        self.learned = tk.StringVar(self)
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)
        heading = ttk.Frame(outer)
        heading.pack(fill="x")
        ttk.Label(heading, text="Interconnection planning", font=("TkDefaultFont", 16, "bold")).pack(side="left")
        if texas:
            ttk.Label(heading, text="Dispatch").pack(side="left", padx=(24, 6))
            for mode, label in (("fixed", "Fixed generation"), ("headroom", "Share MW by headroom")):
                ttk.Radiobutton(heading, text=label, variable=self.dispatch, value=mode).pack(side="left", padx=4)
        ttk.Label(outer, text=f"{self.ws.case.name}  ·  Paired AC power flow with and without the new load").pack(anchor="w")
        form = ttk.Frame(outer)
        form.pack(fill="x", pady=(8, 0))
        inventory = self.ws.working_equipment()
        active = inventory[inventory.in_service]
        buses = active.loc[active.pp_table.eq("bus"), "bus_id"].astype(int).tolist()
        loads = active.loc[active.pp_table.eq("load") & active.bus_id.isin(buses), "bus_id"]
        initial_bus = int(loads.iloc[0]) if len(loads) else next(iter(buses), "")
        self.bus = tk.StringVar(self, value=2132 if texas and 2132 in buses else initial_bus)
        peak = "24" if texas else "0.4" if self.ws.case.case_id in ("cigre_mv", "mv_oberrhein") else "40"
        self.mw = tk.StringVar(self, value=peak)
        self.pf = tk.StringVar(self, value="0.95")
        ttk.Label(form, text="Project bus ID").pack(side="left")
        ttk.Combobox(form, textvariable=self.bus, values=buses, width=10).pack(side="left", padx=(3, 12))
        for label, var in (("Peak MW", self.mw), ("Lagging PF", self.pf)):
            ttk.Label(form, text=label).pack(side="left")
            ttk.Entry(form, textvariable=var, width=8).pack(side="left", padx=(3, 12))
        self.button(form, "Open hourly CSV…", self.open_csv)
        self.button(form, "Six example hours", lambda: self.set_profile(demo_profile(), "Example hourly profile"))
        if texas:
            self.button(form, "Synthetic Texas year", self.texas_year)
        ttk.Label(outer, textvariable=self.profile_name, wraplength=950).pack(anchor="w", pady=(4, 0))
        self.outage_ids = active.loc[active.equipment_id.isin(self.ws.case.branches.branch_id), "equipment_id"].tolist()
        outage_box = ttk.LabelFrame(outer, text="Independent circuit outages · intact network always included")
        outage_box.pack(fill="x", pady=5)
        self.outages = tk.Listbox(outage_box, selectmode="extended", height=3, exportselection=False)
        self.outages.pack(side="left", fill="x", expand=True)
        scroll = ttk.Scrollbar(outage_box, command=self.outages.yview)
        scroll.pack(side="right", fill="y")
        self.outages.configure(yscrollcommand=scroll.set)
        if self.outage_ids:
            self.outages.insert("end", *self.outage_ids)
        if texas and "branch:1" in self.outage_ids:
            self.outages.selection_set(self.outage_ids.index("branch:1"))
        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=4)
        self.button(actions, "Run hourly AC study", self.calculate)
        self.json = self.button(actions, "Export study JSON…", self.export)
        self.csv = self.button(actions, "Export hourly CSV…", lambda: self.export(csv=True))
        ttk.Label(outer, textvariable=self.status, wraplength=940).pack(anchor="w", pady=3)
        self.pages = ttk.Notebook(outer)
        self.pages.pack(fill="both", expand=True)
        states = self.tab("Hourly states")
        self.state_grid = DataGrid(states, height=7)
        self.state_grid.pack(fill="both", expand=True)
        self.state_grid.tree.bind("<<TreeviewSelect>>", lambda _: app.guard(self.select_state, self))
        tools = ttk.Frame(states)
        tools.pack(fill="x", pady=3)
        self.inspect = self.button(tools, "Open hourly network", self.open_snapshot)
        self.model_check = self.button(tools, "Compare GNN with AC…", self.check_gnn)
        ttk.Label(states, textvariable=self.selected_info, wraplength=940).pack(anchor="w")
        ttk.Label(states, textvariable=self.learned, wraplength=940).pack(anchor="w")
        self.constraints = DataGrid(states, height=3)
        self.constraints.pack(fill="both", expand=True)
        schedule = self.tab("Flexible service")
        ttk.Label(schedule, text="Highest common tested service level verified for every selected network state.").pack(anchor="w")
        self.timeline = tk.Canvas(schedule, background="#f4f8f9", highlightthickness=0, height=130)
        self.timeline.pack(fill="x")
        self.timeline.bind("<Configure>", self.draw_schedule)
        self.schedule = DataGrid(schedule)
        self.schedule.pack(fill="both", expand=True)
        ttk.Label(schedule, textvariable=self.storage, wraplength=940).pack(anchor="w", pady=3)
        alternative = self.tab("Circuit upgrade")
        ttk.Label(alternative, text="Test an assumed rating increase with the same profile, criteria and outages.").pack(anchor="w")
        options = ttk.Frame(alternative)
        options.pack(fill="x", pady=5)
        choices = upratable_branches(self.ws)
        self.eligible_upgrades = set(choices)
        self.branch = tk.StringVar(self, value=choices[0] if choices else "")
        self.increase = tk.StringVar(self, value="25")
        ttk.Label(options, text="Circuit").pack(side="left")
        ttk.Combobox(options, textvariable=self.branch, values=choices, width=24).pack(side="left", padx=4)
        ttk.Label(options, text="Rating increase (%)").pack(side="left")
        ttk.Entry(options, textvariable=self.increase, width=8).pack(side="left", padx=4)
        self.uprate = self.button(options, "Run upgrade", self.run_upgrade)
        self.save_upgrade = self.button(options, "Export upgrade JSON…", lambda: self.export(upgrade=True))
        ttk.Label(alternative, textvariable=self.upgrade_info, wraplength=940).pack(anchor="w")
        self.upgrade_grid = DataGrid(alternative)
        self.upgrade_grid.pack(fill="both", expand=True)
        costs = self.tab("Cost comparison")
        ttk.Label(costs, text="Enter project-specific costs in US dollars. Totals cover installation and the modeled hours.").pack(anchor="w")
        assumptions = ttk.Frame(costs)
        assumptions.pack(anchor="w", pady=8)
        self.prices = {}
        for column, (key, label) in enumerate((
            ("flex_usd_per_mwh", "Curtailment ($/MWh)"), ("storage_installed_usd", "Storage installed ($)"),
            ("stored_energy_usd_per_mwh", "Stored energy ($/MWh)"), ("upgrade_installed_usd", "Upgrade installed ($)"),
        )):
            self.prices[key] = tk.StringVar(self)
            ttk.Label(assumptions, text=label).grid(row=0, column=column, padx=(0, 8))
            ttk.Entry(assumptions, textvariable=self.prices[key], width=15).grid(row=1, column=column, sticky="w")
            self.prices[key].trace_add("write", lambda *_: self.clear_costs())
        self.cost_button = ttk.Button(costs, text="Compare costs", command=lambda: app.guard(self.compare_costs, self))
        self.cost_button.pack(anchor="w")
        self.cost_grid = DataGrid(costs)
        self.cost_grid.pack(fill="both", expand=True, pady=5)
        self.drawing_tab = self.tab("Hourly network")
        self.map_status = tk.StringVar(self)
        ttk.Label(self.drawing_tab, textvariable=self.map_status, wraplength=940).pack(anchor="w")
        maps = ttk.Frame(self.drawing_tab)
        maps.pack(fill="x")
        self.map_kind = tk.StringVar(self, value="One-line")
        has_locations = self.ws.case.buses[["lon", "lat"]].notna().all().all()
        for mode in ("One-line", "Geographic atlas"):
            choice = ttk.Radiobutton(maps, text=mode, value=mode, variable=self.map_kind, command=self.switch_map)
            choice.pack(side="left")
            if mode == "Geographic atlas" and not has_locations:
                choice.state(["disabled"])
        self.snapshot_export = self.button(maps, "Export AC snapshot…", self.export_snapshot)
        self.atlas_tools = ttk.Frame(maps)
        self.button(self.atlas_tools, "Zoom in", lambda: self.atlas.zoom(1.5))
        self.button(self.atlas_tools, "Zoom out", lambda: self.atlas.zoom(1 / 1.5))
        self.button(self.atlas_tools, "Fit", lambda: self.atlas.fit())
        self.atlas = HourAtlas(self.drawing_tab, self.inspect_equipment)
        self.atlas_legend = ttk.Label(self.drawing_tab, wraplength=850)
        self.drawing = OneLine(self.drawing_tab, self.inspect_equipment)
        self.drawing.pack(fill="both", expand=True)
        self.drawing.bind("<Configure>", self.redraw)
        profile_tab = self.tab("Input profile")
        ttk.Label(profile_tab, text="CSV columns are hour, background_factor and project_fraction. Each row is one hour, starting at 1.").pack(anchor="w")
        self.profile_grid = DataGrid(profile_tab)
        self.profile_grid.pack(fill="both", expand=True)
        self.gnn_timeline: GnnTimeline | None = None
        if self.ws.case.case_id == "activsg2000":
            self.gnn_timeline = GnnTimeline(self)
            self.pages.add(self.gnn_timeline, text="Voltage GNN candidates")
            self.button(actions, "Screen voltage with GNN…", self.gnn_timeline.start)
        self.set_profile(self.profile, "Single study hour" if texas else "Example hourly profile")
        for v in (self.bus, self.mw, self.pf, self.dispatch):
            v.trace_add("write", lambda *_: self.invalidate())
        for v in (self.branch, self.increase):
            v.trace_add("write", lambda *_: self.clear_upgrade())
        self.outages.bind("<<ListboxSelect>>", lambda _: self.invalidate())

    def tab(self, title: str) -> ttk.Frame:
        """Create a notebook page in this study window."""
        page = ttk.Frame(self.pages, padding=6)
        self.pages.add(page, text=title)
        return page

    def button(self, parent: ttk.Frame, title: str, action: Callable[[], None]) -> ttk.Button:
        """Bind a control to the desktop validation and error display."""
        widget = ttk.Button(parent, text=title, command=lambda: self.app.guard(action, self))
        widget.pack(side="left", padx=(0, 4))
        return widget

    def invalidate(self, *, inputs_changed: bool = True) -> None:
        """Discard every derived output when the original study inputs change."""
        if inputs_changed and self.gnn_timeline is not None:
            self.gnn_timeline.clear()
        self.report = None
        self.checks.clear()
        self.drawing_ws = None
        self.drawing_alert_buses = frozenset()
        self.drawing.delete("all")
        self.atlas.clear()
        self.atlas_legend.configure(text="")
        self.timeline.delete("all")
        self.map_status.set("Select a calculated hourly state and open its network view.")
        self.selected_info.set("")
        self.learned.set("")
        self.storage.set("")
        self.status.set("Ready to study the working case.")
        for grid in (self.state_grid, self.schedule, self.constraints):
            grid.fill(pd.DataFrame(), {})
        for control in (self.json, self.csv, self.inspect, self.model_check, self.uprate, self.cost_button,
                        self.snapshot_export):
            control.state(["disabled"])
        self.clear_upgrade()

    def clear_upgrade(self) -> None:
        """Clear the previous rating alternative after editing either assumption."""
        self.upgrade = None
        self.upgrade_grid.fill(pd.DataFrame(), {})
        self.save_upgrade.state(["disabled"])
        self.upgrade_info.set("Run the hourly study, then select a rated circuit and enter the assumed increase.")
        self.clear_costs()

    def clear_costs(self) -> None:
        self.cost_result = None
        self.cost_grid.fill(pd.DataFrame(), {})

    def compare_costs(self) -> None:
        """Compare user-priced options over this exact study horizon."""
        self.check_case()
        if self.report is None:
            raise ValueError("Run the hourly study before pricing a scenario.")
        prices = {key: float(var.get()) if var.get().strip() else None for key, var in self.prices.items()}
        options = scenario_costs(self.report, **prices, upgrade_report=self.upgrade)
        self.cost_result = {"user_inputs": prices, "options": options,
                            "rating_sensitivity": self.upgrade["metadata"]["rating_sensitivity"] if self.upgrade else None}
        self.cost_grid.fill(pd.DataFrame(options), {
            "option": "Alternative", "status": "Estimate", "curtailed_mwh": "Curtailed MWh",
            "discharged_mwh": "Discharged MWh", "installed_usd": "Installed USD",
            "energy_or_flex_usd": "Energy / flexibility USD", "modeled_horizon_total_usd": "Modeled horizon USD",
        })

    def check_case(self) -> None:
        from .aeg_tk import working_state

        if self.app.ws is not self.ws or working_state(self.ws) != self.case_state:
            self.invalidate()
            raise ValueError("The working case changed. Reopen Interconnection planning for the current inputs.")

    def set_profile(self, profile: list[dict], name: str) -> None:
        """Replace hourly inputs after the entire new profile has validated."""
        self.profile = profile
        description = f"{name} · {len(profile):,} hourly intervals"
        if self.gnn_timeline is not None and len(profile) >= 8760:
            count = len({(r["background_factor"], r["project_fraction"]) for r in profile})
            description += (f" · {count:,} distinct operating points per network state. "
                            "Screen voltage with the GNN first, then verify selected hours with AC.")
        self.profile_name.set(description)
        self.profile_grid.fill(pd.DataFrame(profile), {
            "hour": "Hour", "background_factor": "Existing load multiplier", "project_fraction": "Project fraction",
        })
        self.invalidate()

    def texas_year(self) -> None:
        """Load the reproducible synthetic annual transmission load profile."""
        from .aeg_interconnection_io import texas_year_profile

        self.set_profile(texas_year_profile(), "Synthetic Texas year")

    def open_csv(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Open hourly load profile", filetypes=[("CSV", "*.csv")])
        if path:
            file = Path(path)
            self.set_profile(read_profile_csv(bounded_input(file, MAX_PROFILE_BYTES)), file.name)

    def study_inputs(self) -> dict:
        """Collect the same physical inputs for AC and accelerated screening."""
        self.check_case()
        inputs = dict(bus_id=int(self.bus.get()), peak_mw=float(self.mw.get()), power_factor=float(self.pf.get()),
                      outages=[self.outage_ids[i] for i in self.outages.curselection()], profile=self.profile)
        if self.gnn_timeline is not None:
            inputs["dispatch"] = self.dispatch.get()
        return inputs

    def calculate(self) -> None:
        """Reserve the current inputs and run paired studies on the desktop worker."""
        inputs = self.study_inputs()
        self.invalidate(inputs_changed=False)
        self.app.work(
            lambda progress: run_interconnection(self.ws, **inputs, progress=progress),
            self.show_report, "Hourly interconnection study", self, track_progress=True,
        )

    def show_report(self, report: dict) -> None:
        if any(report["metadata"][key] != value for key, value in self.study_inputs().items()):
            raise ValueError("The study inputs changed. Run the hourly study again.")
        self.report = report
        summary = report["summary"]
        self.status.set(f"{summary['hours']:,} hours · {summary['evaluated_states']:,} states · "
                        f"{summary['clear_states']:,} clear · {summary['constrained_states']:,} constrained · "
                        f"{summary['indeterminate_states']:,} indeterminate")
        rows = pd.DataFrame(report["rows"])
        rows["network"] = rows.outage.fillna("Intact")
        self.state_grid.fill(rows, STATE_COLUMNS)
        self.schedule.fill(pd.DataFrame(report["schedule"]), SCHEDULE_COLUMNS)
        self.draw_schedule()
        sizing = storage_requirement(report)
        if sizing["energy_mwh"] is not None:
            self.storage.set(f"Ideal on-site storage · {display(sizing['peak_mw'])} MW · "
                             f"{display(sizing['peak_mva'])} MVA · {display(sizing['energy_mwh'])} MWh. {sizing['reason']}")
        else:
            self.storage.set(f"Storage estimate · {sizing['reason']}")
        for control in (self.json, self.csv):
            control.state(["!disabled"])
        self.cost_button.state(["!disabled"])
        if self.branch.get():
            self.uprate.state(["!disabled"])
            worst = max((r for r in report["rows"] if r["peak_branch_id"] in self.eligible_upgrades),
                        key=lambda r: r["peak_loading_percent"] or 0, default=None)
            if worst is not None:
                self.branch.set(worst["peak_branch_id"])
        self.pages.select(0)
        self.state_grid.tree.selection_set("0")
        self.select_state()

    def draw_schedule(self, *_: object) -> None:
        """Plot hourly step values, leaving gaps whenever common service is unverified."""
        canvas = self.timeline
        canvas.delete("all")
        if self.report is None:
            return
        schedule = self.report["schedule"]
        peak = max(row["requested_mw"] for row in schedule)
        width, height = max(canvas.winfo_width(), 240), max(canvas.winfo_height(), 100)
        left, right, top, bottom = 55, width - 22, 26, height - 25
        canvas.create_text(left, 10, anchor="w", text="Requested MW", fill="#28578f")
        canvas.create_text(left + 120, 10, anchor="w", text="Verified MW", fill="#107a5b")
        canvas.create_text(left - 4, top, anchor="e", text=display(peak))
        canvas.create_text(left - 4, bottom, anchor="e", text="0")
        canvas.create_line(left, top, left, bottom, right, bottom, fill="#8fa2ab")
        canvas.create_text(left, bottom + 5, anchor="nw", text="Hour 1")
        if len(schedule) > 1:
            canvas.create_text(right, bottom + 5, anchor="ne", text=f"Hour {len(schedule):,}")
        step = (right - left) / len(schedule)
        for field, color, line_width in (("requested_mw", "#28578f", 4), ("verified_served_mw", "#107a5b", 2)):
            points: list[float] = []
            for i, row in enumerate(schedule):
                value = row[field]
                if value is None:
                    if points:
                        canvas.create_line(*points, fill=color, width=line_width)
                        points.clear()
                    continue
                y = bottom - (bottom - top) * value / (peak or 1.0)
                points.extend((left + step * i, y, left + step * (i + 1), y))
            if points:
                canvas.create_line(*points, fill=color, width=line_width)

    def selected_row(self) -> dict:
        self.check_case()
        selected = self.state_grid.tree.selection()
        if self.report is None or not selected:
            raise ValueError("Select a calculated hourly state.")
        return self.report["rows"][int(selected[0])]

    def select_state(self, *_: object) -> None:
        self.learned.set("")
        if self.report is None or not self.state_grid.tree.selection():
            self.inspect.state(["disabled"])
            self.model_check.state(["disabled"])
            self.constraints.fill(pd.DataFrame(), {})
            self.selected_info.set("")
            return
        row = self.selected_row()
        self.constraints.fill(pd.DataFrame(row["constraints"]), CONSTRAINT_COLUMNS)
        diagnostic = " · ".join(str(message) for message in row["diagnostics"])
        self.selected_info.set(f"Hour {row['hour']} · {row['outage'] or 'Intact'} · {row['mitigation_status']}. {diagnostic}")
        self.inspect.state(["!disabled"])
        eligible = (self.ws.case.case_id == "activsg2000" or
                    (row["outage"] is None and self.ws.case.case_id in ("mv_oberrhein", "cigre_mv")))
        self.model_check.state(["!disabled" if eligible else "disabled"])
        checked = self.checks.get((row["hour"], row["outage"]))
        if checked:
            descriptions = []
            for name, metrics in checked["targets"].items():
                value = metrics["mae"]
                target = f"{name} violation classification" if metrics["unit"] == "class" else name
                error = f"MAE {display(value)} {metrics.get('mae_unit', metrics['unit'])}" if value is not None else "MAE —"
                descriptions.append(f"{target} · {error} · F1 {display(metrics['violation_f1']) or 'n/a'} · "
                                    f"{metrics['missed']} missed · {metrics['false_alerts']} false alerts")
            for target, reason in checked.get("unavailable", {}).items():
                descriptions.append(f"{target} unavailable · {reason}")
            self.learned.set(f"{checked['device']} · " + "  |  ".join(descriptions))

    def open_snapshot(self) -> None:
        """Draw the chosen hourly AC state without replacing the editor's solved state."""
        row = self.selected_row()
        focus = row["constraints"][0]["equipment_id"] if row["constraints"] else None
        self.solve_snapshot(row, focus=focus)

    def _map_status(self, text: str) -> None:
        """Keep dispatch changes and source limits visible while inspecting equipment."""
        report = self.drawing_ws.report if self.drawing_ws else None
        if report and (schedule := report.get("dispatch_summary")):
            text += (f"\nScheduled generation change from base · {schedule['change_mw']:+.3f} MW "
                     f"across {schedule['changed_units']:,} units")
        violations = report["source_limit_violations"] if report else []
        if violations:
            detail = " ".join(source_limit_message(v) for v in violations[:2])
            text += f"\nSource limit violations ({len(violations)}) · {detail}"
        self.map_status.set(text)

    def solve_snapshot(self, row: dict, *, focus: str | None = None, candidate: dict | None = None) -> None:
        """Solve a chosen AC result or learned candidate at its actual input setpoints."""
        inputs = self.study_inputs()
        bus, pf = inputs["bus_id"], inputs["power_factor"]

        def done(result: dict) -> None:
            if inputs != self.study_inputs():
                return
            if candidate is not None:
                check_schedule(inputs["dispatch"], candidate["schedule_sha256"], result.get("dispatch_summary"))
            view = Workspace(self.ws.case, edits=self.ws.edits.copy(), names=self.ws.names.copy(),
                             parameters=self.ws.parameters.copy(), limits=self.ws.limits)
            title = f"Hour {row['hour']} · {row['outage'] or 'Intact'} · {row['requested_mw']:g} MW"
            view.reports[title] = {**result, "interconnection_hour": row["hour"],
                                   "project_peak_mw": inputs["peak_mw"], "project_power_factor": pf}
            if candidate is not None:
                view.reports[title]["gnn_candidate"] = candidate
            view.selected_report = title
            if len(view.case.buses) > 64:
                view.focus(focus if focus is not None and focus in self.ws.case.equipment.equipment_id.values
                           else f"bus:{bus}")
                view.execute("grow")
            self.drawing_ws = view
            self.drawing_alert_buses = frozenset(candidate["alert_buses"]) if candidate is not None else frozenset()
            self.atlas.clear()
            self.snapshot_export.state(["!disabled"])
            counts = result["summary"]
            voltage = (f"{counts['low_buses']} low (blue), {counts['high_buses']} high (red) across "
                       f"{counts['monitored_buses']} buses" if counts["monitored_buses"] else "Voltage unassessed")
            thermal = (f"{counts['overloaded_branches']} overloads (orange) across {counts['monitored_branches']} circuits"
                       if counts["monitored_branches"] else "Loading unassessed")
            self._map_status(f"{title} · AC {result['status']} · {voltage} · {thermal}")
            self.pages.select(self.drawing_tab)
            self.switch_map()
        self.app.work(lambda: solve_interconnection_snapshot(self.ws, bus_id=bus, requested_mw=row["requested_mw"],
                      power_factor=pf, background_factor=row["background_factor"], outage=row["outage"],
                      dispatch=inputs.get("dispatch", "fixed")),
                      done, "Solving hourly network view", self)

    def export_snapshot(self) -> None:
        """Export the selected hourly AC solution with its demand and contingency inputs."""
        self.check_case()
        if self.drawing_ws is None:
            raise ValueError("Open an hourly network or verify a GNN candidate with AC.")
        data = json.dumps(self.drawing_ws.report, indent=2, allow_nan=False).encode()
        self.app.write_output(data, ".json", self)

    def redraw(self, *_: object) -> None:
        if self.drawing_ws is not None:
            self.drawing.draw(self.drawing_ws)

    def switch_map(self) -> None:
        """Inspect the same solved state as a local electrical diagram or whole geographic network."""
        if self.map_kind.get() == "Geographic atlas":
            self.drawing.pack_forget()
            self.atlas_tools.pack(side="left")
            legend = "Project bus ◇ gold     AC low voltage · blue     AC high voltage · red     Overload · orange"
            if self.drawing_alert_buses:
                legend += "     GNN voltage alert ○ purple"
            self.atlas_legend.configure(text=legend)
            self.atlas_legend.pack(side="bottom", anchor="w")
            self.atlas.pack(fill="both", expand=True)
            if self.drawing_ws is not None and self.atlas.buses.empty:
                self.atlas.set_view(self.drawing_ws, int(self.bus.get()), self.drawing_alert_buses)
        else:
            self.atlas.pack_forget()
            self.atlas_tools.pack_forget()
            self.atlas_legend.pack_forget()
            self.drawing.pack(fill="both", expand=True)
            self.redraw()

    def inspect_equipment(self, uid: str) -> None:
        if self.drawing_ws is not None:
            report = self.drawing_ws.report
            records = report["buses"] if uid.startswith("bus:") else report["branches"]
            row = next((r for r in records if r.get("equipment_id") == uid or r.get("branch_id") == uid), {})
            quantities = (("vm_pu", "pu"), ("loading_percent", "% loading"), ("p_from_mw", "MW from"),
                          ("q_from_mvar", "Mvar from"))
            values = [f"{display(row[field])} {label}" for field, label in quantities if row.get(field) is not None]
            self._map_status(" · ".join([self.drawing_ws.selected_report, uid, self.ws.working_name(uid), *values]))

    def run_upgrade(self) -> None:
        self.check_case()
        if self.report is None:
            raise ValueError("Run the hourly study before testing an upgrade.")
        original, branch, increase = self.report, self.branch.get(), float(self.increase.get())
        self.clear_upgrade()
        def done(result: dict) -> None:
            self.check_case()
            if self.report is not original:
                return
            self.upgrade = result
            self.save_upgrade.state(["!disabled"])
            before, after = original["summary"], result["summary"]
            self.upgrade_info.set(f"{branch} · +{increase:g}% rating · constrained states "
                                  f"{before['constrained_states']} → {after['constrained_states']} · indeterminate states "
                                  f"{before['indeterminate_states']} → {after['indeterminate_states']}")
            self.upgrade_grid.fill(pd.DataFrame(result["schedule"]), SCHEDULE_COLUMNS)
        self.app.work(lambda progress: run_uprate(self.ws, original, branch, increase, progress=progress),
                      done, "Testing circuit rating upgrade", self, track_progress=True)

    def check_gnn(self) -> None:
        """Compare supported checkpoints for the selected hour with AC on matching inputs."""
        from .aeg_interconnection_options import project_crosscheck

        row = self.selected_row()
        if self.report is None:
            raise ValueError("Run the hourly AC study before comparing GNN predictions.")
        report, hour = self.report, row["hour"]
        def run(device: str) -> None:
            def done(result: dict) -> None:
                if self.report is not report:
                    return
                self.checks[hour, row["outage"]] = {**result, "outage": row["outage"]}
                self.select_state()
            self.app.work(lambda: project_crosscheck(self.ws, report, hour, device, outage=row["outage"]),
                          done, "Comparing GNN with AC", self)
        self.choose_device("Run GNN against AC", run)

    def choose_device(self, label: str, callback: Callable[[str], None]) -> None:
        """Select an available inference device for an hourly model task."""
        from .gnn_device import available_devices

        devices = available_devices()
        chooser = tk.Toplevel(self)
        chooser.title(label + " · " + self.ws.case.name)
        chooser.transient(self)
        chooser.grab_set()
        picker = ttk.Combobox(chooser, values=list(devices.values()), state="readonly", width=32)
        picker.pack(padx=12, pady=8)
        picker.current(0)
        def run() -> None:
            device = list(devices)[picker.current()]
            chooser.destroy()
            self.grab_set()
            self.app.guard(lambda: callback(device), self)
        ttk.Button(chooser, text=label, command=run).pack(pady=(0, 8))
        chooser.protocol("WM_DELETE_WINDOW", lambda: (chooser.destroy(), self.grab_set()))

    def export(self, *, csv: bool = False, upgrade: bool = False) -> None:
        self.check_case()
        report = self.upgrade if upgrade else self.report
        if report is None:
            raise ValueError("Calculate a study for the current inputs before exporting.")
        if not csv and not upgrade and self.cost_result is not None:
            report = {**report, "cost_comparison": self.cost_result}
        if not csv and not upgrade and self.checks:
            report = {**report, "gnn_crosschecks": list(self.checks.values())}
        data = report_csv(report) if csv else json.dumps(report, indent=2, allow_nan=False).encode()
        self.app.write_output(data, ".csv" if csv else ".json", self)
