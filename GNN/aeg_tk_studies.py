"""Native study windows backed by AEGLab's existing physical and learned models."""

from __future__ import annotations

import hashlib
import json
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING

import pandas as pd

from .aeg_andes_worker import andes_python, checked_trace, live_stability
from .aeg_case import MAX_UPLOAD_BYTES, load_upload
from .aeg_dynamic_case import validate_dyr
from .aeg_rlc import MAX_BYTES as RLC_BYTES
from .aeg_rlc import read_netlist, run_transient
from .aeg_tk_widgets import DataGrid
from .aspen_case import MAX_BYTES as OLX_BYTES
from .aspen_case import inspect_olx
from .aspen_fault import FaultSpec, solve_olx_fault
from .raw_interchange import _source_records

if TYPE_CHECKING:
    from .aeg_tk import Desktop

DEMO = Path(__file__).with_name("demo")
ENGINES = {
    "Dynamics": "ANDES · positive-sequence time-domain simulation",
    "EMT": "AEGLab · time-domain linear RLC circuit",
    "Short circuit": "AEGLab · symmetrical-component bus faults",
    "Graph learning": "PyTorch · working feeder checkpoint with independent AC verification",
}


def bounded_input(path: Path, limit: int) -> bytes:
    """Read a private study input while enforcing the domain reader's byte limit."""
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError(f"Use a nonempty {path.name} with at most {limit:,} bytes.")
    return data


class Specialist(tk.Toplevel):
    """Open the actual model inputs and inspect returned channels or equipment readings."""

    def __init__(self, app: Desktop, study: str) -> None:
        super().__init__(app.root)
        self.app, self.study = app, study
        self.title(f"{study} · AEGLab")
        self.geometry("1000x750")
        self.transient(app.root)
        self.grab_set()
        self.caption = tk.StringVar(self)
        self.fields: dict[str, tk.StringVar] = {}
        self.sources: dict[str, bytes] = {}
        self.report: dict | None = None
        self.rows = pd.DataFrame()
        self.event_source: dict = {}
        self.event_values: dict[str, str] = {}
        self.channel = tk.StringVar(self)
        self.status = tk.StringVar(self)
        outer = ttk.Frame(self, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text=study, font=("TkDefaultFont", 17, "bold")).pack(anchor="w")
        ttk.Label(outer, text=ENGINES[study]).pack(anchor="w")
        bar = ttk.Frame(outer)
        bar.pack(fill="x", pady=8)
        if study != "Graph learning":
            ttk.Button(bar, text="Open study files…", command=lambda: app.guard(self.open_files, self)).pack(
                side="left"
            )
        ttk.Label(bar, textvariable=self.caption).pack(side="left", padx=8)
        self.form = ttk.Frame(outer)
        self.form.pack(fill="x")
        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=7)
        self.run = ttk.Button(
            controls, text=f"Run {study.lower()}", command=lambda: app.guard(self.calculate, self)
        )
        self.run.pack(side="left")
        self.save = ttk.Button(controls, text="Export report…", command=lambda: app.guard(self.export, self))
        self.save.pack(side="left", padx=5)
        self.csv = ttk.Button(
            controls, text="Export readings…", command=lambda: app.guard(lambda: self.export(True), self)
        )
        self.csv.pack(side="left")
        ttk.Label(outer, textvariable=self.status, wraplength=950).pack(anchor="w", pady=3)
        self.pages = ttk.Notebook(outer)
        self.pages.pack(fill="both", expand=True)
        self.model = DataGrid(self.pages)
        self.result = DataGrid(self.pages)
        self.pages.add(self.model, text="Study model")
        self.pages.add(self.result, text="Calculated readings")
        self.plotpage = ttk.Frame(self.pages)
        self.channel_box = ttk.Combobox(self.plotpage, textvariable=self.channel, state="readonly", width=40)
        self.channel_box.pack(anchor="w", pady=5)
        self.channel_box.bind("<<ComboboxSelected>>", self.plot)
        self.plot_area = tk.Canvas(self.plotpage, bg="#f4f8f9", highlightthickness=0)
        self.plot_area.pack(fill="both", expand=True)
        self.plot_area.bind("<Configure>", self.plot)
        try:
            if study == "Dynamics":
                self.load_files((DEMO / "psse/three_bus.raw", DEMO / "psse/three_bus.dyr"))
            elif study == "EMT":
                self.load_files((DEMO / "emt/series_energization.cir",))
            elif study == "Short circuit":
                self.load_files((DEMO / "formats/aspen_fault_example.olx",))
            else:
                self.configure_gnn()
        except (ValueError, ImportError, OSError):
            self.destroy()
            raise

    def input(self, key: str, label: str, default: object, options: list | None = None) -> None:
        """Render an engineering quantity or discrete model choice with a visible label."""
        index = len(self.fields)
        box = ttk.Frame(self.form)
        box.grid(row=index // 5, column=index % 5, sticky="w", padx=(0, 12), pady=3)
        ttk.Label(box, text=label).pack(anchor="w")
        var = tk.StringVar(self, value=str(default))
        self.fields[key] = var
        control = (
            ttk.Combobox(box, textvariable=var, values=options, state="readonly", width=23)
            if options is not None
            else ttk.Entry(box, textvariable=var, width=13)
        )
        control.pack(anchor="w")
        var.trace_add("write", lambda *_: self.invalidate())

    def invalidate(self) -> None:
        """Clear studies that belong to a prior configuration before displaying new inputs."""
        self.report = None
        self.rows = pd.DataFrame()
        self.save.state(["disabled"])
        self.csv.state(["disabled"])
        self.result.fill(self.rows, {})
        if str(self.plotpage) in self.pages.tabs():
            self.pages.forget(self.plotpage)
        self.pages.select(self.model)
        self.status.set("Choose study settings and run to calculate new readings.")

    def reset_form(self) -> None:
        for child in self.form.winfo_children():
            child.destroy()
        self.fields.clear()
        self.event_source = {}
        self.event_values = {}
        self.run.state(["!disabled"])
        self.invalidate()

    def open_files(self) -> None:
        if self.study == "Dynamics":
            raw = filedialog.askopenfilename(
                parent=self, title="Choose the dynamics base", filetypes=[("PSS®E PTI 32/33", "*.raw")]
            )
            if not raw:
                return
            dyr = filedialog.askopenfilename(
                parent=self,
                title="Choose matching machine and control models",
                filetypes=[("PSS®E dynamic data", "*.dyr")],
            )
            if dyr:
                self.load_files((Path(raw), Path(dyr)))
        else:
            ext = "*.cir *.net" if self.study == "EMT" else "*.olx"
            path = filedialog.askopenfilename(
                parent=self, title=f"Open {self.study} model", filetypes=[("Study model", ext)]
            )
            if path:
                self.load_files((Path(path),))

    def load_files(self, paths: tuple[Path, ...]) -> None:
        """Validate the complete replacement before discarding the previous study."""
        limit = {"Dynamics": MAX_UPLOAD_BYTES, "EMT": RLC_BYTES, "Short circuit": OLX_BYTES}[self.study]
        source = tuple(bounded_input(path, limit) for path in paths)
        if self.study == "Dynamics":
            case = load_upload(paths[0].name, source[0])
            _, raw_tables = _source_records(source[0])
            models = validate_dyr(source[1], {(int(g[0]), g[1].strip()) for g in raw_tables["generator"]})
            table = case.equipment
            bus_ids = case.buses.bus_id.astype(int).tolist()
            columns = {
                "equipment_id": "Equipment ID",
                "kind": "Kind",
                "name": "Name",
                "bus_id": "Bus",
                "from_bus": "From bus",
                "to_bus": "To bus",
            }
        elif self.study == "EMT":
            circuit = read_netlist(source[0])
            table = pd.DataFrame([asdict(part) for part in circuit.elements])
            # Tuples hold the component magnitude or the source waveform arguments.
            table["values"] = table["values"].astype(str)
            columns = {
                "name": "Component",
                "kind": "Type",
                "positive": "From node",
                "negative": "To node",
                "waveform": "Input law",
                "values": "Source values (SI)",
            }
        else:
            case = inspect_olx(source[0])
            table = case.buses
            columns = {
                "bus_number": "Bus number",
                "name": "Name",
                "nominal_kv": "Base kV",
                "bus_id": "Source GUID",
            }
        self.reset_form()
        self.sources = {p.name: d for p, d in zip(paths, source, strict=True)}
        self.caption.set(" + ".join(self.sources))
        self.model.fill(table, columns)
        if self.study == "Dynamics":
            self.pair = source
            self.dynamic_buses = set(bus_ids)
            self.base_mva = float(case.net.sn_mva)
            self.input("bus", "Faulted bus", bus_ids[-1], bus_ids)
            self.input("start", "Apply at (s)", 1.0)
            self.input("clear", "Clear at (s)", 1.1)
            self.input("stop", "Stop at (s)", 12.0)
            self.input("rf", "Fault R (pu)", 0.0)
            self.input("xf", "Fault X (pu)", 0.0001)
            ttk.Button(
                self.form,
                text="Read IDV or PY event…",
                command=lambda: self.app.guard(self.dynamic_event, self),
            ).grid(row=1, column=2, sticky="w")
            self.caption.set(self.caption.get() + " · " + ", ".join(f"{n} {k}" for k, n in models.items()))
            if andes_python() is None:
                self.run.state(["disabled"])
                self.status.set(
                    "Live dynamics requires the ANDES environment. Install GNN/requirements-dynamics.txt and set AEGLAB_ANDES_PYTHON to its interpreter."
                )
        elif self.study == "EMT":
            self.circuit = circuit
            sources = [
                p.name for p in circuit.elements if p.kind in ("V", "I") and p.waveform in ("dc", "pwl")
            ]
            if sources:
                self.input("scenario", "Source disturbance", "As supplied", ["As supplied", "Add pulse"])
                self.input("source", "Source ID", sources[0], sources)
                self.input("start", "Pulse start (s)", circuit.duration_s / 4)
                self.input("clear", "Restore at (s)", circuit.duration_s / 2)
                self.input("ramp", "Edge duration (s)", max(circuit.timestep_s, circuit.duration_s / 100))
                self.input("level", "Offset (V or A)", 1.0)
            self.caption.set(self.caption.get() + f" · {len(circuit.nodes)} nodes · {circuit.duration_s:g} s")
        else:
            self.olx = case
            self.bus_lookup = {
                f"{r.bus_number} · {r.name} · {r.nominal_kv:g} kV · {r.bus_id}": r.bus_id
                for r in table.itertuples()
            }
            labels = list(self.bus_lookup)
            self.input("bus", "Faulted bus", labels[min(1, len(labels) - 1)], labels)
            self.input("fault", "Fault connection", "3PH", ["3PH", "LL-BC", "1LG-A", "2LG-BC"])
            self.input("prefault", "Prefault voltage (pu)", 1.0)
            self.input("r", "Fault R (Ω)", 0.0)
            self.input("x", "Fault X (Ω)", 0.0)
            self.outages = {"Intact network": None}
            self.outages.update(
                {
                    f"{r.circuit_id} · {r.branch_id}": r.branch_id
                    for r in case.branches.itertuples()
                    if r.kind == "LINE"
                }
            )
            self.input("outage", "Pre-fault line outage", "Intact network", list(self.outages))
            ttk.Button(
                self.form, text="Read fault file…", command=lambda: self.app.guard(self.flt, self)
            ).grid(row=1, column=1, sticky="w")

    def dynamic_event(self) -> None:
        """Load a recognized data-only disturbance into the displayed settings."""
        from .aeg_dynamic_event import read_psse_event

        path = filedialog.askopenfilename(
            parent=self,
            title="Import numeric timed-fault settings",
            filetypes=[("PSS®E data-only event", "*.idv *.py")],
        )
        if not path:
            return
        payload = bounded_input(Path(path), MAX_UPLOAD_BYTES)
        event = read_psse_event(Path(path).name, payload, self.base_mva, self.dynamic_buses)
        for key, value in {
            "bus": event.bus,
            "start": event.start_s,
            "clear": event.clear_s,
            "stop": event.stop_s,
            "rf": event.rf_pu,
            "xf": event.xf_pu,
        }.items():
            self.fields[key].set(value)
        self.remember_event(Path(path), payload, "Timed-fault settings")

    def remember_event(self, path: Path, data: bytes, event: str) -> None:
        self.event_source = {"name": path.name, "sha256": hashlib.sha256(data).hexdigest(), "event": event}
        self.event_values = {key: value.get() for key, value in self.fields.items()}
        self.status.set(f"Loaded {event} from {path.name}. Review the settings before running.")

    def flt(self) -> None:
        """Select one named bolted fault from an ASPEN v15 FLT matching the displayed OLX."""
        from .aspen_flt import read_flt

        raw = filedialog.askopenfilename(
            parent=self,
            title="Select a supported ASPEN bus-fault file",
            filetypes=[("ASPEN fault definitions", "*.flt")],
        )
        if not raw:
            return
        path = Path(raw)
        data = bounded_input(path, 64 * 1024)
        events = dict(read_flt(data, self.olx))
        chooser = tk.Toplevel(self)
        chooser.title("Select a fault")
        chooser.transient(self)
        chooser.grab_set()
        selected = tk.StringVar(chooser, value=next(iter(events)))
        ttk.Label(chooser, text=path.name, padding=8).pack(anchor="w")
        ttk.Combobox(chooser, textvariable=selected, values=list(events), state="readonly", width=45).pack(
            padx=8
        )

        def apply() -> None:
            event = events[selected.get()]
            bus = next(label for label, guid in self.bus_lookup.items() if guid == event.bus_id)
            for key, value in {
                "bus": bus,
                "fault": event.connection,
                "prefault": event.prefault_pu,
                "r": event.r_ohm,
                "x": event.x_ohm,
                "outage": "Intact network",
            }.items():
                self.fields[key].set(value)
            self.remember_event(path, data, selected.get())
            chooser.destroy()
            self.grab_set()

        ttk.Button(chooser, text="Use event", command=apply).pack(pady=8)
        chooser.protocol("WM_DELETE_WINDOW", lambda: (chooser.destroy(), self.grab_set()))

    def configure_gnn(self) -> None:
        from .aeg_gnn import compatibility
        from .gnn_device import available_devices

        ws = self.app.ws
        self.reset_form()
        self.caption.set(ws.case.name + " · current working case")
        self.model.fill(
            ws.working_equipment(),
            {"equipment_id": "Equipment ID", "kind": "Kind", "bus_id": "Bus", "name": "Name"},
        )
        self.input("target", "Prediction target", "voltage", ["voltage", "thermal"])
        devices = available_devices()
        self.input("device", "Inference device", next(iter(devices)), list(devices))
        reason = compatibility(ws)
        if reason:
            self.run.state(["disabled"])
            self.status.set(
                reason + " Open an Oberrhein or CIGRE MV library feeder using File → Public library."
            )

    def calculate(self) -> None:
        """Freeze event parameters before starting an independent solver job."""
        values = {key: v.get() for key, v in self.fields.items()}
        if self.study == "Dynamics":

            def job():
                start = float(values["start"])
                report, csv = live_stability(
                    self.pair,
                    bus=int(values["bus"]),
                    duration=float(values["clear"]) - start,
                    start_s=start,
                    stop_s=float(values["stop"]),
                    rf_pu=float(values["rf"]),
                    xf_pu=float(values["xf"]),
                )
                return report, checked_trace(report, csv)
        elif self.study == "EMT":
            source = next(iter(self.sources.values()))

            def job():
                circuit = self.circuit
                event = {}
                if values.get("scenario") == "Add pulse":
                    from .aeg_rlc import source_pulse

                    spec = {k: float(values[k]) for k in ("start", "clear", "ramp", "level")}
                    derived = source_pulse(
                        source, values["source"], spec["start"], spec["clear"], spec["ramp"], spec["level"]
                    )
                    circuit = read_netlist(derived)
                    event = {
                        "source": values["source"],
                        "start_s": spec["start"],
                        "clear_s": spec["clear"],
                        "ramp_s": spec["ramp"],
                        "level": spec["level"],
                        "original_sha256": hashlib.sha256(source).hexdigest(),
                    }
                report, frame = run_transient(circuit)
                if event:
                    report["source_pulse"] = event
                return report, frame
        elif self.study == "Short circuit":
            data = next(iter(self.sources.values()))
            outage = self.outages[values["outage"]]
            spec = FaultSpec(
                self.bus_lookup[values["bus"]],
                values["fault"],
                float(values["r"]),
                float(values["x"]),
                float(values["prefault"]),
                **({"outage_branch_id": outage} if outage else {}),
            )

            def job():
                report = solve_olx_fault(data, spec)
                return report, pd.DataFrame(report["phase_currents"])
        else:
            from .aeg_gnn import screen_working_case

            def job():
                screen = screen_working_case(self.app.ws, values["target"], values["device"], verify_ac=True)
                return screen.metadata, screen.rows

        self.invalidate()
        self.app.work(job, self.present, f"Running {self.study.lower()}", self)

    def present(self, result: tuple[dict, pd.DataFrame]) -> None:
        """Display full outputs with units, preserving original numeric samples for export."""
        self.report, self.rows = result
        self.report = dict(self.report)
        if self.event_source:
            self.report["event_file"] = {
                **self.event_source,
                "settings_edited": self.event_values != {key: v.get() for key, v in self.fields.items()},
            }
        if self.sources:
            self.report["desktop_inputs"] = {
                k: hashlib.sha256(v).hexdigest() for k, v in self.sources.items()
            }
        labels = {"rms_ka": "Current RMS (kA)", "angle_deg": "Angle (°)", "time_s": "Time (s)"}
        if self.study == "Graph learning":
            unit = self.report["unit"]
            labels.update(
                {
                    k: f"{k.replace('_', ' ')} ({unit})"
                    for k in ("gnn_estimate", "ac_value", "radial_estimate", "gnn_minus_ac")
                }
            )
        self.result.fill(self.rows, {key: labels.get(key, key) for key in self.rows})
        self.pages.select(self.result)
        self.status.set(f"Calculated {len(self.rows):,} readings · {self.caption.get()}")
        if "time_s" in self.rows and len(self.rows.columns) > 1:
            channels = [c for c in self.rows if c != "time_s"]
            self.channel.set(channels[0])
            self.channel_box.configure(values=channels)
            self.pages.add(self.plotpage, text="Waveforms")
            self.pages.select(self.plotpage)
            self.after_idle(self.plot)
        self.csv.state(["!disabled"])
        self.save.state(["!disabled"])

    def plot(self, *_: object) -> None:
        """Display all recorded samples of the selected trace with labeled axes."""
        if self.channel.get() not in self.rows or "time_s" not in self.rows:
            return
        import numpy as np

        x = self.rows.time_s.to_numpy(dtype=float)
        y = self.rows[self.channel.get()].to_numpy(dtype=float)
        area = self.plot_area
        area.delete("all")
        w, h = max(100, area.winfo_width()), max(100, area.winfo_height())
        miny, maxy = float(y.min()), float(y.max())
        xx = 70 + (x - x.min()) / max(float(np.ptp(x)), 1e-12) * (w - 95)
        yy = h - 48 - (y - miny) / max(maxy - miny, 1e-12) * (h - 90)
        area.create_line(65, 32, 65, h - 45, w - 20, h - 45, fill="#657c86")
        area.create_line(*np.column_stack([xx, yy]).ravel().tolist(), fill="#08776a", width=2)
        area.create_text(70, 14, anchor="w", text=self.channel.get())
        area.create_text(59, 40, anchor="e", text=f"{maxy:.4g}")
        area.create_text(59, h - 47, anchor="e", text=f"{miny:.4g}")
        area.create_text(70, h - 25, anchor="w", text=f"{x.min():g} s")
        area.create_text(w - 22, h - 25, anchor="e", text=f"{x.max():g} s")

    def export(self, csv: bool = False) -> None:
        if self.report is None:
            return
        data = (
            self.rows.to_csv(index=False).encode()
            if csv
            else json.dumps(self.report, indent=2, allow_nan=False).encode()
        )
        self.app.write_output(data, ".csv" if csv else ".json", self)
