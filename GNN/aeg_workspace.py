"""Study-session navigation, reversible case changes and result selection for AEGLab."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .aeg_case import AegCase
from .aeg_contingency_file import ContingencySet
from .aeg_parameters import parameter_overrides, source_properties
from .aeg_studies import StudyLimits, run_contingencies, solve_case


@dataclass
class Workspace:
    """Keep source identity, user edits, diagram history and solve results in one session."""

    case: AegCase
    visible: frozenset[int] = field(init=False)
    focus_bus: int = field(init=False)
    focus_branch: str | None = None
    edits: dict[str, bool] = field(default_factory=dict)
    parameters: dict[str, dict[str, float | None]] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict, kw_only=True)
    view_history: list = field(default_factory=list)
    edit_history: list = field(default_factory=list)
    reports: dict[str, dict] = field(default_factory=dict)
    sweep_report: dict | None = None
    selected_report: str | None = None
    limits: StudyLimits = field(default_factory=StudyLimits)
    contingency_set: ContingencySet | None = None
    _items: pd.DataFrame = field(init=False, repr=False)
    _links: pd.DataFrame = field(init=False, repr=False)
    _all_buses: frozenset[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._items = self.case.equipment.set_index("equipment_id", drop=False, verify_integrity=True)
        self._links = self.case.branches.set_index("branch_id", drop=False, verify_integrity=True)
        self._all_buses = frozenset(map(int, self.case.buses.bus_id))
        self.focus_bus = int(self.case.buses.bus_id.iloc[0])
        self.visible = self._all_buses if len(self._all_buses) <= 64 else self._neighbors(frozenset([self.focus_bus]))

    def _neighbors(self, seed: frozenset[int]) -> frozenset[int]:
        """Traverse physical connectivity, including open equipment for inspection."""
        links = self._links
        incident = links[links.from_bus.isin(seed) | links.to_bus.isin(seed)]
        neighbors = seed.union(map(int, incident.from_bus), map(int, incident.to_bus))
        switches = self._items.loc[self._items.pp_table.eq("switch"), ["from_bus", "to_bus"]].dropna()
        connected = switches[switches.from_bus.isin(seed) | switches.to_bus.isin(seed)]
        return neighbors.union(map(int, connected.from_bus), map(int, connected.to_bus))

    def _set_view(self, buses: frozenset[int], center: int, branch: str | None = None) -> None:
        if (buses, center, branch) == (self.visible, self.focus_bus, self.focus_branch):
            return
        self.view_history.append((self.visible, self.focus_bus, self.focus_branch))
        self.visible, self.focus_bus, self.focus_branch = buses, center, branch

    def _item(self, equipment_id: str) -> pd.Series:
        if equipment_id not in self._items.index:
            raise ValueError(f"Unknown equipment ID {equipment_id!r}. Search the equipment inventory.")
        return self._items.loc[equipment_id]

    def _terminals(self, equipment_id: str) -> tuple[list[int], str | None]:
        item = self._item(equipment_id)
        branch = equipment_id if equipment_id in self._links.index else item.get("branch_id")
        branch = str(branch) if pd.notna(branch) and branch in self._links.index else None
        record = self._links.loc[branch] if branch else item
        ends = [int(record[key]) for key in ("from_bus", "to_bus", "bus_id") if pd.notna(record.get(key))]
        if not ends:
            raise ValueError(f"The source contains no mapped bus for {equipment_id}.")
        return ends, branch

    def focus(self, equipment_id: str, *, append: bool = False) -> None:
        """Open or add an item's actual source bus or terminal pair to the current drawing."""
        ends, branch = self._terminals(equipment_id)
        seed = frozenset(ends)
        self._set_view(seed | self.visible if append else seed, ends[0], branch)

    def active(self, equipment_id: str) -> bool:
        """Return the edited switching/service flag or its original case value."""
        return self.edits.get(equipment_id, bool(self._item(equipment_id).in_service))

    def _clear_results(self) -> None:
        self.reports.clear()
        self.sweep_report = None
        self.selected_report = None

    def set_limits(self, limits: StudyLimits) -> None:
        """Invalidate study outputs whenever the assessment criteria change."""
        if limits != self.limits:
            self.limits = limits
            self._clear_results()

    @property
    def change_count(self) -> int:
        """Count working service flags and individual setpoint overrides."""
        return len(self.edits) + len(self.names) + sum(len(fields) for fields in self.parameters.values())

    def working_equipment(self, *, include_readings: bool = False) -> pd.DataFrame:
        """Return current inputs and optionally attach separately identified solved device readings."""
        data = self._items.copy()
        data["source_in_service"] = data["in_service"]
        if self.edits:
            data.loc[list(self.edits), "in_service"] = pd.Series(self.edits)
        if self.names:
            data.loc[list(self.names), "name"] = pd.Series(self.names)
        for uid, fields in self.parameters.items():
            for key, value in fields.items():
                data.at[uid, key] = value
        if include_readings and self.report:
            readings = self.report.get("device_bus_injections", {})
            for quantity in ("p_mw", "q_mvar"):
                data["solved_" + quantity] = data.index.map({uid: row[quantity] for uid, row in readings.items()})
        return data.reset_index(drop=True)

    def property_values(self, equipment_id: str) -> dict[str, str | float | bool | None]:
        """Return the working display name, service flag and supported physical inputs for one record."""
        item = self._item(equipment_id)
        return {"name": self.names.get(equipment_id, str(item["name"])), "in_service": self.active(equipment_id),
                **source_properties(self.case.net, item), **self.parameters.get(equipment_id, {})}

    def editable_values(self, equipment_id: str) -> dict[str, float]:
        """Return current finite physical input values for legacy numeric editors."""
        item = self._item(equipment_id)
        values = {**source_properties(self.case.net, item), **self.parameters.get(equipment_id, {})}
        return {key: value for key, value in values.items() if value is not None}

    def working_name(self, equipment_id: str) -> str:
        """Return a working display name while retaining the immutable equipment key."""
        return self.names.get(equipment_id, str(self._item(equipment_id)["name"]))

    def name_override(self, equipment_id: str, name: str) -> str | None:
        """Normalize a display name. Blank or the source name restores the source label."""
        original = str(self._item(equipment_id)["name"])
        if not isinstance(name, str) or any(not char.isprintable() for char in name):
            raise ValueError("Enter a single-line equipment name using printable characters.")
        label = name.strip()
        if not label or label == original:
            return None
        if len(label) > 120:
            raise ValueError("Equipment names are limited to 120 characters.")
        return label

    def update_properties(self, equipment_id: str, *, name: str | None = None, in_service: bool | None = None,
                          values: dict[str, float | None] | None = None) -> None:
        """Validate the whole property form before applying it as a single reversible edit."""
        item = self._item(equipment_id)
        if in_service is not None and type(in_service) is not bool:
            raise ValueError("Service state must be true or false.")
        active = self.active(equipment_id) if in_service is None else in_service
        alias = self.names.get(equipment_id) if name is None else self.name_override(equipment_id, name)
        changes = self.parameters.get(equipment_id, {})
        if values is not None:
            if not isinstance(values, dict):
                raise ValueError("Supply a mapping of equipment properties.")
            if values:
                changes = parameter_overrides(self.case.net, item, {**changes, **values})
        if (changes == self.parameters.get(equipment_id, {}) and active == self.active(equipment_id)
                and alias == self.names.get(equipment_id)):
            return
        # Nested device maps are replaced as units, so the undo snapshot can be shallow.
        self.edit_history.append((self.edits.copy(), self.parameters.copy(), self.names.copy()))
        if active != bool(item.in_service):
            self.edits[equipment_id] = active
        else:
            self.edits.pop(equipment_id, None)
        if alias is None:
            self.names.pop(equipment_id, None)
        else:
            self.names[equipment_id] = alias
        if changes:
            self.parameters[equipment_id] = changes
        else:
            self.parameters.pop(equipment_id, None)
        self._clear_results()

    def set_parameters(self, equipment_id: str, values: dict[str, float | None]) -> None:
        """Apply a single reversible input transaction and invalidate prior results."""
        if not values:
            raise ValueError("Supply one or more setpoint fields.")
        self.update_properties(equipment_id, values=values)

    def set_service(self, equipment_id: str, in_service: bool) -> None:
        """Set the independent service flag (or switch position) on the working copy."""
        if type(in_service) is not bool:
            raise ValueError("Service state must be true or false.")
        self.update_properties(equipment_id, in_service=in_service)

    def execute(self, action: str, **params: Any) -> str:
        """Dispatch explicit GUI or assistant actions against the active case only."""
        if action == "list":
            kind = str(params.get("kind", "all")).casefold()
            items = self._items
            if kind in ("bus", "buses"):
                ids = self.case.buses.equipment_id
            elif kind in ("branch", "branches"):
                ids = self.case.branches.branch_id
            elif kind == "generation":
                ids = items.loc[items.pp_table.isin(["gen", "sgen", "ext_grid"]), "equipment_id"]
            else:
                if kind != "all":
                    items = items[items.kind.str.casefold().eq(kind) | items.pp_table.str.casefold().eq(kind)]
                ids = items.equipment_id
            return f"{len(ids):,} items. " + ", ".join(map(str, ids.iloc[:25])) + (" …" if len(ids) > 25 else "")
        if action == "state":
            return f"{self.case.name} · {len(self.visible):,} visible buses · {self.change_count} working changes."
        if action == "focus_bus":
            bus = int(params["bus_id"])
            if bus not in self._all_buses:
                raise ValueError(f"Bus {bus} is absent from this case.")
            self._set_view(frozenset([bus]), bus)
        elif action in ("focus", "focus_branch", "append"):
            equipment_id = str(params["equipment_id"])
            if action == "focus_branch" and equipment_id not in self._links.index:
                raise ValueError(f"{equipment_id} is not a branch in this case.")
            self.focus(equipment_id, append=action == "append")
        elif action == "grow_at":
            ends, branch = self._terminals(str(params["equipment_id"]))
            self._set_view(self.visible | self._neighbors(frozenset(ends)), ends[0], branch)
        elif action == "grow":
            self._set_view(self._neighbors(self.visible), self.focus_bus, self.focus_branch)
        elif action == "shrink":
            if self.view_history:
                self.visible, self.focus_bus, self.focus_branch = self.view_history.pop()
        elif action == "all":
            self._set_view(self._all_buses, self.focus_bus, self.focus_branch)
        elif action == "set_service":
            key = str(params["equipment_id"])
            state = params["in_service"]
            self.set_service(key, state)
            return f"{key} is {'in service / closed' if state else 'out of service / open'} in the working case."
        elif action == "set_parameters":
            key = str(params["equipment_id"])
            self.set_parameters(key, params["values"])
            return f"Updated the working setpoints for {key}."
        elif action == "undo_edit":
            if self.edit_history:
                self.edits, self.parameters, self.names = self.edit_history.pop()
                self._clear_results()
            return f"{self.change_count} working changes."
        elif action == "run_ac":
            report = solve_case(self.case, dict(self.edits), limits=self.limits, parameters=self.parameters,
                                include_device_readings=True)
            self.label_report(report)
            self.selected_report = "Base case"
            self.reports[self.selected_report] = report
            return self.execute("results")
        elif action == "run_sweep":
            from .aeg_sweep import run_sweep

            self.sweep_report = None
            self.sweep_report = run_sweep(self.case, self.edits, limits=self.limits, parameters=self.parameters, progress=params.get("progress"))
            self.sweep_report["working_names"] = self.names.copy()
            outcomes = ", ".join(f"{n} {label}" for label, n in self.sweep_report["status_counts"].items())
            return (f"{self.case.name} · {self.sweep_report['attempted']} independent circuit outages · {outcomes}. "
                    "Open Study results for the full sweep and downloads.")
        elif action == "run_contingencies":
            outages = list(params["outages"])
            source = params.get("contingency_set")
            names = {}
            if source is not None:
                if not isinstance(source, ContingencySet) or source.case_sha256 != self.case.source_sha256:
                    raise ValueError("The contingency definitions must match the current source case.")
                names = {uid: name for name, uid in source.definitions}
                if any(uid not in names for uid in outages):
                    raise ValueError("Each selected outage must occur in the supplied contingency definitions.")
            reports = run_contingencies(self.case, dict(self.edits), outages, limits=self.limits,
                                        parameters=self.parameters, include_device_readings=True)
            if not reports:
                raise ValueError("Select at least one contingency.")
            self.reports = {key: value for key, value in self.reports.items() if key == "Base case"}
            for key, report in zip(outages, reports, strict=True):
                self.label_report(report)
                if source is not None:
                    report["contingency_definition"] = {"name": names[key], "file": source.filename,
                                                        "sha256": source.sha256, "case_sha256": source.case_sha256}
                self.reports[f"N−1 · {key}"] = report
            self.selected_report = f"N−1 · {outages[0]}"
            return f"Completed {len(reports)} individual outage studies. " + self.execute("results")
        elif action == "violations":
            if not self.report:
                return "Run power flow or a contingency to see calculated violations."
            kind = str(params.get("kind", "all"))
            if kind not in ("all", "high", "low", "thermal"):
                raise ValueError("Choose low, high, thermal or all.")
            coverage = self.report["summary"]
            buses = coverage["monitored_buses"] if kind != "thermal" else 0
            circuits = coverage["monitored_branches"] if kind in ("all", "thermal") else 0
            scope = []
            if kind != "thermal":
                scope.append(f"{buses} buses assessed" if buses else "voltage unassessed")
            if kind in ("all", "thermal"):
                scope.append(f"{circuits} circuits assessed" if circuits else "thermal loading unassessed")
            hits = []
            if kind == "all" and self.report["source_limit_violations"]:
                from .aeg_dispatch import source_limit_message

                hits.extend(source_limit_message(row).rstrip(".") for row in self.report["source_limit_violations"])
            for row in self.report["buses"]:
                status = row["voltage_status"].lower()
                if status in ("low", "high") and kind in ("all", status):
                    hits.append(f"{row['equipment_id']} {row['vm_pu']:.4f} pu ({status})")
            if kind in ("all", "thermal"):
                hits.extend(f"{row['equipment_id']} {row['loading_percent']:.1f}%"
                            for row in self.report["branches"] if row["thermal_status"] == "Overloaded")
            heading = f"{self.selected_report} · {self.report['status']} · {', '.join(scope)}."
            if not (buses or circuits or hits):
                return heading
            count = "1 observed violation" if len(hits) == 1 else f"{len(hits)} observed violations"
            details = " " + ". ".join(hits[:20]) + (" …" if len(hits) > 20 else ".") if hits else ""
            return f"{heading} {count}.{details}"
        elif action == "results":
            if self.selected_report is None:
                return "Run power flow or a contingency to see calculated results."
            report = self.reports[self.selected_report]
            summary = report["summary"]
            voltage = (f"{summary['low_buses']} low and {summary['high_buses']} high among "
                       f"{summary['monitored_buses']} assessed buses" if summary["monitored_buses"] else "voltage unassessed")
            thermal = (f"{summary['overloaded_branches']} overloaded among {summary['monitored_branches']} assessed circuits"
                       if summary["monitored_branches"] else "thermal loading unassessed")
            sources = "source P/Q limits unassessed"
            if report["status"] in ("converged", "partial supply"):
                count = summary["source_limit_violations"]
                sources = f"{count} source P/Q limit violation" + ("s" if count != 1 else "")
            supply = f"unsupplied buses {summary['unsupplied_buses']}"
            if summary["unsupplied_buses"]:
                supply += f" ({summary['unsupplied_scheduled_load_mw']:.6g} MW scheduled load)"
            return f"{self.selected_report} · {report['status']}. {voltage}, {thermal}, {sources}, {supply}."
        else:
            raise ValueError(f"Unknown study action {action!r}.")
        return f"The one-line shows {len(self.visible):,} of {len(self._all_buses):,} buses."

    def label_report(self, report: dict) -> None:
        """Attach working labels to a solved report while retaining source equipment IDs."""
        report["working_names"] = self.names.copy()
        if self.names:
            for group in ("buses", "branches"):
                for row in report[group]:
                    if row["equipment_id"] in self.names:
                        row["name"] = self.names[row["equipment_id"]]

    @property
    def report(self) -> dict | None:
        """Return the selected result for the current working copy."""
        return self.reports.get(self.selected_report)

    def bus_diagram(self, bus: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return one bus, its neighboring terminals and its own incident circuits without changing the open diagram."""
        if bus not in self._all_buses:
            raise ValueError(f"Bus {bus} is absent from this case.")
        buses, branches = self.diagram(bus_ids=self._neighbors(frozenset([bus])))
        return buses, branches[branches.from_bus.eq(bus) | branches.to_bus.eq(bus)].reset_index(drop=True)

    def diagram(self, *, bus_ids: frozenset[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Attach the selected solve to the displayed source IDs without modifying the model."""
        visible = self.visible if bus_ids is None else bus_ids
        buses = self.case.buses[self.case.buses.bus_id.isin(visible)].copy()
        branches = self._links[self._links.from_bus.isin(visible) & self._links.to_bus.isin(visible)].copy()
        buses["AC status"] = "Unsolved"
        branches["status"] = "In service"
        for frame, key in ((buses, "equipment_id"), (branches, "branch_id")):
            frame["name"] = frame[key].map(self._items["name"])
            if self.names:
                frame["name"] = frame[key].map(self.names).fillna(frame["name"])
            override = frame[key].map(self.edits).astype("boolean")
            base = frame[key].map(self._items.in_service)
            frame["in_service"] = override.where(override.notna(), base).astype(bool)
        offline_buses = set(buses.loc[~buses.in_service, "bus_id"])
        offline_ends = branches.from_bus.isin(offline_buses) | branches.to_bus.isin(offline_buses)
        branches.loc[offline_ends & branches.in_service, ["status", "in_service"]] = ["Bus out of service", False]
        switches = self._items[self._items.pp_table.eq("switch")]
        if "branch_id" in switches:
            closed = switches.in_service.copy()
            for key, value in self.edits.items():
                if key in closed.index:
                    closed.at[key] = value
            open_branches = branches.branch_id.isin(switches.loc[~closed, "branch_id"])
            branches.loc[open_branches, ["status", "in_service"]] = ["Open switch", False]
        branches.loc[~branches.in_service & branches.status.eq("In service"), "status"] = "Out of service"
        buses.loc[~buses.in_service, "AC status"] = "Out of service"
        if self.report:
            bv = pd.DataFrame(self.report["buses"])
            br = pd.DataFrame(self.report["branches"])
            if not bv.empty:
                lookup = bv.set_index("bus_id")
                buses["in_service"] = buses.bus_id.map(lookup.in_service)
                buses["AC voltage (pu)"] = buses.bus_id.map(lookup.vm_pu)
                buses["AC angle (°)"] = buses.bus_id.map(lookup.angle_degree)
                buses["AC status"] = buses.bus_id.map(lookup.voltage_status)
            if not br.empty:
                lookup = br.set_index("branch_id")
                for field, label in (("p_from_mw", "AC from (MW)"), ("q_from_mvar", "AC from (Mvar)"),
                                     ("p_to_mw", "AC to (MW)"), ("q_to_mvar", "AC to (Mvar)"),
                                     ("loading_percent", "AC loading (%)"), ("rating_type", "AC rating type"),
                                     ("thermal_status", "AC thermal status")):
                    branches[label] = branches.branch_id.map(lookup[field])
                connection = branches.branch_id.map(lookup.connection_status)
                off = connection.isin(["Out of service", "Open switch", "Bus out of service", "Unsupplied"])
                branches.loc[off, "status"] = connection[off]
                branches.loc[off, "in_service"] = False
        return buses, branches.reset_index(drop=True)
