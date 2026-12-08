"""AEGLab native desktop for editing cases and running power-system studies."""

from __future__ import annotations

import json
import logging
import sys
import tkinter as tk
import webbrowser
from argparse import ArgumentParser
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event
from tkinter import filedialog, messagebox, ttk
from typing import Any

import pandas as pd

# A direct script launch puts GNN/ on the import path. Its parent contains the package.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from GNN.aeg_case import DEMO_CASES, MAX_UPLOAD_BYTES, load_demo, load_upload
from GNN.aeg_casefile import MAX_CASEFILE_BYTES, open_case, save_case
from GNN.aeg_contingency_file import read_contingencies
from GNN.aeg_network_tables import matching_records
from GNN.aeg_scenario import save_scenario
from GNN.aeg_tk_studies import ENGINES, Specialist, bounded_input
from GNN.aeg_tk_widgets import DataGrid, OneLine, edit_properties
from GNN.aeg_workspace import Workspace
from GNN.output_files import new_output

LOG = logging.getLogger(__name__)
GUIDE_URL = "https://amirexirpe.com/GNN/AEGLAB_HELP.html"


def load_workspace(path: Path) -> Workspace:
    """Open only editable AC formats or a source-verified AEGLab case."""
    if path.suffix.lower() == ".aegcase":
        return open_case(bounded_input(path, MAX_CASEFILE_BYTES))
    return Workspace(load_upload(path.name, bounded_input(path, MAX_UPLOAD_BYTES)))


def working_state(ws: Workspace) -> dict:
    """Identify edits and criteria independently of export time."""
    state = json.loads(save_scenario(ws))
    state.pop("saved_utc", None)
    return state


class Desktop:
    """Native shared-case editor, one-line, AC results and separate study workspaces."""

    def __init__(self, root: tk.Tk, ws: Workspace) -> None:
        self.root, self.ws = root, ws
        self.saved = working_state(ws)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aeg-desktop")
        self.running = False
        root.title("AEGLab · Advanced Engineering Graph Lab")
        root.geometry("1310x810")
        root.minsize(820, 590)
        self.title = tk.StringVar(root)
        self.caption = tk.StringVar(root)
        self.status = tk.StringVar(root, value="Select equipment and double-click to inspect its properties.")
        self.group = tk.StringVar(root, value="All equipment")
        self.query = tk.StringVar(root)
        self.report_key = tk.StringVar(root)
        self.result_group = tk.StringVar(root, value="Buses")
        self._draw_pending = None
        self.menu()
        header = tk.Frame(root, bg="#142f3e", padx=16, pady=10)
        header.pack(fill="x")
        tk.Label(header, text="AEGLab", font=("Helvetica", 19, "bold"), bg="#142f3e", fg="white").pack(
            side="left", padx=(0, 20)
        )
        tk.Label(
            header, textvariable=self.title, font=("Helvetica", 13, "bold"), bg="#142f3e", fg="white"
        ).pack(side="left")
        tk.Label(header, textvariable=self.caption, bg="#142f3e", fg="#bce1d9").pack(side="right")
        bar = ttk.Frame(root, padding=(10, 7))
        bar.pack(fill="x")
        for title, fn in (
            ("Open case…", self.open_case),
            ("Save As…", self.save),
            ("Run AC power flow", self.run_ac),
            ("Contingencies", self.contingencies),
            ("Interconnection", self.interconnection),
            *((item, lambda s=item: self.specialist(s)) for item in ENGINES),
        ):
            ttk.Button(bar, text=title, command=lambda f=fn: self.guard(f)).pack(side="left", padx=2)
        self.pages = ttk.Notebook(root)
        self.pages.pack(fill="both", expand=True, padx=10, pady=(0, 5))
        network = ttk.Panedwindow(self.pages, orient="horizontal")
        self.pages.add(network, text="Network & one-line")
        left = ttk.Frame(network, padding=8)
        right = ttk.Frame(network, padding=8)
        network.add(left, weight=2)
        network.add(right, weight=3)
        root.after(120, lambda: network.sashpos(0, int(network.winfo_width() * 0.42)))
        ttk.Label(left, text="Equipment inventory", font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        search = ttk.Frame(left)
        search.pack(fill="x", pady=5)
        self.groups = ttk.Combobox(search, textvariable=self.group, state="readonly", width=17)
        self.groups.pack(side="left", padx=(0, 6))
        ttk.Label(search, text="Find").pack(side="left")
        ttk.Entry(search, textvariable=self.query).pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.grid = DataGrid(left)
        self.grid.pack(fill="both", expand=True)
        self.grid.tree.bind("<Double-Button-1>", self.row_edit)
        self.grid.tree.bind("<Return>", lambda _: self.edit_selected())
        editbar = ttk.Frame(left)
        editbar.pack(fill="x", pady=(6, 0))
        for title, fn in (
            ("Properties…", self.edit_selected),
            ("Bus view", self.focus),
            ("Undo edit", self.undo),
        ):
            ttk.Button(editbar, text=title, command=lambda f=fn: self.guard(f)).pack(side="left", padx=2)
        drawingbar = ttk.Frame(right)
        drawingbar.pack(fill="x", pady=(0, 5))
        ttk.Label(drawingbar, text="Electrical one-line", font=("TkDefaultFont", 13, "bold")).pack(
            side="left"
        )
        for label, action in (("Whole case", "all"), ("Grow", "grow"), ("Back", "shrink")):
            ttk.Button(drawingbar, text=label, command=lambda a=action: self.navigate(a)).pack(
                side="right", padx=2
            )
        self.drawing = OneLine(right, self.edit)
        meters = ttk.Frame(right)
        meters.pack(fill="x")
        for label, flag in self.drawing.meters.items():
            ttk.Checkbutton(
                meters, text=label, variable=flag, command=lambda: self.drawing.draw(self.ws)
            ).pack(side="left")
        self.drawing.pack(fill="both", expand=True)
        self.drawing.bind("<Configure>", self.resize)
        ttk.Label(
            right,
            text="Low voltage · blue     High voltage · red     Overloaded circuit · orange     Open · dashed",
        ).pack(anchor="w", pady=4)
        results = ttk.Frame(self.pages, padding=8)
        self.pages.add(results, text="AC results")
        controls = ttk.Frame(results)
        controls.pack(fill="x", pady=4)
        self.reports = ttk.Combobox(controls, textvariable=self.report_key, state="readonly", width=39)
        self.reports.pack(side="left", padx=4)
        self.reports.bind("<<ComboboxSelected>>", self.switch_report)
        groups = ttk.Combobox(
            controls, textvariable=self.result_group, state="readonly", values=["Buses", "Branches"], width=12
        )
        groups.pack(side="left", padx=4)
        groups.bind("<<ComboboxSelected>>", lambda _: self.refresh_results())
        ttk.Button(controls, text="Export result JSON…", command=lambda: self.guard(self.export_report)).pack(
            side="right"
        )
        self.results = DataGrid(results)
        self.results.pack(fill="both", expand=True)
        ttk.Label(root, textvariable=self.status, anchor="w", wraplength=1200, padding=(12, 5)).pack(fill="x")
        self.query.trace_add("write", lambda *_: self.refresh_grid())
        self.groups.bind("<<ComboboxSelected>>", lambda _: self.refresh_grid())
        self.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def menu(self) -> None:
        bar = tk.Menu(self.root)
        menu = tk.Menu(bar, tearoff=False)
        menu.add_command(label="Open AC case…", command=lambda: self.guard(self.open_case))
        examples = tk.Menu(menu, tearoff=False)
        for key, title in DEMO_CASES.items():
            examples.add_command(label=title, command=lambda k=key: self.guard(lambda: self.open_library(k)))
        menu.add_cascade(label="Public library", menu=examples)
        menu.add_command(label="Save working case as…", command=lambda: self.guard(self.save))
        menu.add_separator()
        menu.add_command(label="Close window", command=self.close)
        bar.add_cascade(label="File", menu=menu)
        study = tk.Menu(bar, tearoff=False)
        study.add_command(label="Run AC power flow", command=lambda: self.guard(self.run_ac))
        study.add_command(label="Contingencies", command=lambda: self.guard(self.contingencies))
        study.add_command(label="Interconnection planning…", command=lambda: self.guard(self.interconnection))
        for title in ENGINES:
            study.add_command(label=title, command=lambda s=title: self.guard(lambda: self.specialist(s)))
        bar.add_cascade(label="Study", menu=study)
        help_menu = tk.Menu(bar, tearoff=False)
        help_menu.add_command(label="Desktop instructions", command=lambda: self.guard(self.instructions))
        help_menu.add_command(label="Study and file guide", command=lambda: webbrowser.open(GUIDE_URL))
        bar.add_cascade(label="Help", menu=help_menu)
        self.root.configure(menu=bar)

    def instructions(self) -> None:
        """Read the shipped desktop guide without a network connection."""
        from tkinter.scrolledtext import ScrolledText

        contents = Path(__file__).with_name("AEGLAB_DESKTOP.md").read_text(encoding="utf-8")
        window = tk.Toplevel(self.root)
        window.title("Desktop instructions · AEGLab")
        view = ScrolledText(window, wrap="word", width=94, height=32, padx=12, pady=10)
        view.pack(fill="both", expand=True)
        view.insert("1.0", contents)
        view.configure(state="disabled")

    def guard(self, action: Callable[[], Any], owner: tk.Misc | None = None) -> None:
        """Show recoverable validation and filesystem errors without dropping the current case."""
        try:
            action()
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            messagebox.showerror("AEGLab", str(exc), parent=owner or self.root)

    def work(self, job: Callable, done: Callable, title: str, owner: tk.Misc | None = None,
             *, track_progress: bool = False) -> None:
        """Run jobs off the Tk event loop and publish results on its owner thread."""
        if self.running:
            return
        self.running = True
        parent = owner or self.root
        busy = tk.Toplevel(parent)
        busy.title(title)
        busy.transient(parent)
        busy.protocol("WM_DELETE_WINDOW", busy.bell)
        busy.grab_set()
        label = ttk.Label(busy, text=title + "…", padding=14)
        label.pack()
        progress = ttk.Progressbar(busy, mode="determinate" if track_progress else "indeterminate", length=290)
        progress.pack(padx=14, pady=(0, 12))
        updates: SimpleQueue[tuple[int, int, str]] = SimpleQueue()
        cancel = Event()

        def notify(count: int, total: int, detail: str) -> None:
            if cancel.is_set():
                raise CancelledError()
            updates.put((count, total, detail))

        if track_progress:
            button = ttk.Button(busy, text="Cancel study")

            def stop() -> None:
                cancel.set()
                label.configure(text="Stopping at the next study progress update…")
                button.state(["disabled"])

            button.configure(command=stop)
            button.pack(pady=(0, 10))
            future = self.pool.submit(job, notify)
        else:
            progress.start()
            future = self.pool.submit(job)

        def finish() -> None:
            latest = None
            try:
                while True:
                    latest = updates.get_nowait()
            except Empty:
                pass
            if latest is not None and not cancel.is_set():
                count, total, detail = latest
                progress.configure(maximum=max(total, 1), value=count)
                label.configure(text=f"{count:,}/{total:,} · {detail}")
            if not future.done():
                self.root.after(80, finish)
                return
            self.running = False
            progress.stop()
            busy.destroy()
            if owner is not None and owner.winfo_exists():
                owner.grab_set()
            try:
                value = future.result()
                if cancel.is_set():
                    self.status.set(f"{title} cancelled.")
                else:
                    done(value)
            except CancelledError:
                self.status.set(f"{title} cancelled.")
            except Exception as exc:
                # Surface unexpected backend errors as well as expected failures at the desktop boundary.
                LOG.exception("Desktop study failed during %s", title)
                self.status.set(f"{title} failed. {exc}")
                messagebox.showerror(title, str(exc), parent=parent)

        self.root.after(60, finish)

    def refresh(self) -> None:
        self.title.set(self.ws.case.name)
        self.caption.set(
            f"{len(self.ws.case.buses):,} buses · {len(self.ws.case.branches):,} circuits · {self.ws.change_count} working edits"
        )
        self.inventory = self.ws.working_equipment()
        self.groups.configure(values=["All equipment", *sorted(self.inventory.kind.unique())])
        self.refresh_grid()
        self.refresh_results()
        self.drawing.draw(self.ws)

    def refresh_grid(self) -> None:
        records = matching_records(self.inventory, self.query.get())
        if self.group.get() != "All equipment":
            records = records[records.kind.eq(self.group.get())]
        self.grid.fill(
            records,
            {
                "equipment_id": "Equipment ID",
                "kind": "Type",
                "name": "Working name",
                "bus_id": "Bus",
                "from_bus": "From bus",
                "to_bus": "To bus",
                "p_mw": "Setpoint MW",
                "q_mvar": "Setpoint Mvar",
            },
        )

    def refresh_results(self) -> None:
        self.reports.configure(values=list(self.ws.reports))
        self.report_key.set(self.ws.selected_report or "")
        report = self.ws.report
        key = self.result_group.get().lower()
        data = pd.DataFrame(report[key] if report else [])
        labels = {
            "equipment_id": "Equipment ID",
            "bus_id": "Bus",
            "vm_pu": "Voltage (pu)",
            "angle_degree": "Angle (°)",
            "voltage_status": "Voltage check",
            "from_bus": "From bus",
            "to_bus": "To bus",
            "p_from_mw": "From MW",
            "q_from_mvar": "From Mvar",
            "p_to_mw": "To MW",
            "q_to_mvar": "To Mvar",
            "loading_percent": "Loading (%)",
            "thermal_status": "Thermal check",
            "connection_status": "Connection",
            "rating_type": "Applied rating",
        }
        self.results.fill(data, labels)

    def switch_report(self, *_: object) -> None:
        self.ws.selected_report = self.report_key.get()
        self.refresh_results()
        self.drawing.draw(self.ws)
        self.status.set(self.ws.execute("results"))

    def resize(self, *_: object) -> None:
        if self._draw_pending:
            self.root.after_cancel(self._draw_pending)
        self._draw_pending = self.root.after(50, self.redraw)

    def redraw(self) -> None:
        self._draw_pending = None
        self.drawing.draw(self.ws)

    def edit(self, uid: str) -> None:
        def updated() -> None:
            self.refresh()
            self.status.set(f"Working properties applied for {uid}.")

        self.guard(lambda: edit_properties(self.root, self.ws, uid, updated))

    def row_edit(self, event: tk.Event) -> None:
        selected = self.grid.tree.identify_row(event.y)
        if selected:
            self.grid.tree.selection_set(selected)
            self.edit_selected()

    def edit_selected(self) -> None:
        row = self.grid.selected()
        if row is None:
            self.status.set("Select a bus, circuit or device in the equipment inventory.")
        else:
            self.edit(str(row.equipment_id))

    def focus(self) -> None:
        row = self.grid.selected()
        if row is None:
            raise ValueError("Select a bus, circuit or device first.")
        self.ws.focus(str(row.equipment_id))
        self.navigate("grow")

    def navigate(self, action: str) -> None:
        self.status.set(self.ws.execute(action))
        self.drawing.draw(self.ws)

    def undo(self) -> None:
        self.status.set(self.ws.execute("undo_edit"))
        self.refresh()

    def dirty_ok(self) -> bool:
        return self.saved == working_state(self.ws) or messagebox.askyesno(
            "Working case", "Discard unsaved working-case edits?", parent=self.root, default="no"
        )

    def replace(self, ws: Workspace) -> None:
        self.ws = ws
        self.saved = working_state(ws)
        self.group.set("All equipment")
        self.query.set("")
        self.pages.select(0)
        self.refresh()
        self.status.set("Opened " + ws.case.name + ".")

    def open_case(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Open an editable AC case",
            filetypes=[
                (
                    "AEGLab, PSS®E RAW, PSLF EPC, PowerWorld AUX or MATPOWER",
                    "*.aegcase *.raw *.epc *.aux *.m *.gz",
                )
            ],
        )
        if path and self.dirty_ok():
            self.work(lambda: load_workspace(Path(path)), self.replace, "Opening AC case")

    def open_library(self, case_id: str) -> None:
        if self.dirty_ok():
            self.work(lambda: Workspace(load_demo(case_id)), self.replace, "Opening library case")

    def write_output(self, data: bytes, suffix: str, owner: tk.Misc) -> bool:
        """Save atomically under a new filename while preserving original study files."""
        path = filedialog.asksaveasfilename(
            parent=owner,
            title="Save as a new file",
            defaultextension=suffix,
            filetypes=[(suffix + " file", "*" + suffix)],
            confirmoverwrite=False,
        )
        if not path:
            return False
        with new_output(Path(path)) as pending:
            pending.write_bytes(data)
        self.status.set("Saved " + str(path))
        return True

    def save(self) -> None:
        if self.write_output(save_case(self.ws), ".aegcase", self.root):
            self.saved = working_state(self.ws)

    def run_ac(self) -> None:
        def done(summary: str) -> None:
            self.refresh()
            self.status.set(summary)

        self.work(lambda: self.ws.execute("run_ac"), done, "AC power flow")

    def export_report(self) -> None:
        if self.ws.report is None:
            raise ValueError("Run power flow or an outage before exporting.")
        self.write_output(json.dumps(self.ws.report, indent=2, allow_nan=False).encode(), ".json", self.root)

    def specialist(self, study: str) -> None:
        Specialist(self, study)

    def contingencies(self) -> None:
        OutageWindow(self)

    def interconnection(self) -> None:
        """Open the hourly large-load study on the current working network."""
        from GNN.aeg_tk_interconnection import InterconnectionWindow

        InterconnectionWindow(self)

    def close(self) -> None:
        if self.running:
            self.root.bell()
            return
        if self.dirty_ok():
            self.pool.shutdown(wait=False)
            self.root.destroy()


class OutageWindow(tk.Toplevel):
    """Run one independent N−1 case per selected circuit or named file definition."""

    def __init__(self, app: Desktop) -> None:
        super().__init__(app.root)
        self.app, self.ws = app, app.ws
        self.title("Contingencies · " + self.ws.case.name)
        self.transient(app.root)
        self.grab_set()
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text=self.ws.case.name, font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        self.caption = tk.StringVar(self)
        ttk.Label(outer, textvariable=self.caption).pack(anchor="w")
        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=5)
        ttk.Button(controls, text="Open CON or CSV…", command=lambda: app.guard(self.open_file, self)).pack(
            side="left"
        )
        ttk.Button(controls, text="Network circuits", command=lambda: self.populate(None)).pack(side="left")
        self.list = tk.Listbox(outer, selectmode="extended", width=68, height=15, exportselection=False)
        self.list.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(outer, orient="vertical", command=self.list.yview)
        self.list.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        ttk.Button(self, text="Run selected outages", command=lambda: app.guard(self.solve, self)).pack(
            anchor="e", padx=12, pady=7
        )
        self.populate(self.ws.contingency_set)

    def populate(self, source: Any) -> None:
        self.source = source
        self.caption.set(
            (source.filename if source else "Working network circuits") + " · Independent AC solutions"
        )
        pairs = (
            source.definitions
            if source
            else [(uid, uid) for uid in self.ws.case.branches.branch_id if self.ws.active(uid)]
        )
        self.ids = [uid for _, uid in pairs]
        self.list.delete(0, "end")
        for name, uid in pairs:
            self.list.insert("end", name if name == uid else f"{name} · {uid}")
        if pairs:
            self.list.selection_set(0)

    def open_file(self) -> None:
        path = filedialog.askopenfilename(parent=self, filetypes=[("Named branch openings", "*.con *.csv")])
        if path:
            file = Path(path)
            source = read_contingencies(self.ws.case, file.name, bounded_input(file, 1024**2))
            self.ws.contingency_set = source
            self.populate(source)

    def solve(self) -> None:
        outages = [self.ids[i] for i in self.list.curselection()]
        if not outages:
            raise ValueError("Select at least one outage.")

        def job() -> str:
            if "Base case" not in self.ws.reports:
                self.ws.execute("run_ac")
            return self.ws.execute("run_contingencies", outages=outages, contingency_set=self.source)

        def done(summary: str) -> None:
            self.destroy()
            self.app.refresh()
            self.app.status.set(summary)
            self.app.pages.select(1)

        self.app.work(job, done, "AC contingency analysis", self)


def main() -> None:
    """Start the local desktop with a working copy of a supplied case or teaching example."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", type=Path, help="An editable AC case or .aegcase working copy")
    parser.add_argument(
        "--solve", action="store_true", help="Run an intact AC power flow after opening the case"
    )
    args = parser.parse_args()
    root = tk.Tk()
    root.withdraw()
    try:
        ws = load_workspace(args.case) if args.case else Workspace(load_demo("raw3"))
        desktop = Desktop(root, ws)
        root.deiconify()
        if args.solve:
            root.after_idle(desktop.run_ac)
        root.mainloop()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        messagebox.showerror("AEGLab desktop", str(exc), parent=root)
        root.destroy()
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
