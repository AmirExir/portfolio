"""Exercise portable working copies and the opt-in native Tk event loop."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

try:
    import tkinter as tk
    from tkinter import ttk
except ImportError:
    tk = None

DEMO = Path(__file__).resolve().parents[1] / "demo"


@unittest.skipIf(tk is None, "Python's optional Tk binding is unavailable")
class DesktopCaseTests(unittest.TestCase):
    def test_one_line_distinguishes_report_outage_and_unsupplied_bus(self) -> None:
        from GNN.aeg_case import load_demo
        from GNN.aeg_tk_widgets import OneLine
        from GNN.aeg_workspace import Workspace

        # Capture drawing commands without starting a Tk event loop.
        canvas = MagicMock()
        canvas.winfo_width.return_value = 640
        canvas.winfo_height.return_value = 480
        ws = Workspace(load_demo("raw3"))
        ws.execute("run_contingencies", outages=["generator:205:G2", "bus:205"])
        OneLine.draw(canvas, ws)
        colors = {call.kwargs["tags"][0]: call.kwargs["outline"] for call in canvas.create_oval.call_args_list}
        self.assertNotEqual(colors["uid=generator:205:G2"], colors["uid=generator:101:G1"])
        self.assertTrue(ws.active("generator:205:G2"))
        ws.selected_report = "N−1 · bus:205"
        canvas.reset_mock()
        OneLine.draw(canvas, ws)
        labels = [call.kwargs["text"] for call in canvas.create_text.call_args_list]
        self.assertTrue(any("205" in label and "Out of service" in label for label in labels))
        self.assertTrue(any("330" in label and "Unsupplied" in label for label in labels))

    def test_terminal_launch_commands_show_desktop_help(self) -> None:
        package_dir = DEMO.parent
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        for cwd, args in (
            (package_dir, ["aeg_tk.py"]),
            (package_dir.parent, ["-m", "GNN.aeg_tk"]),
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, *args, "--help"],
                    cwd=cwd, env=env, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--solve", result.stdout)
                self.assertIn(".aegcase", result.stdout)

    def test_native_save_reopens_edits_and_preserves_original(self) -> None:
        from GNN.aeg_casefile import save_case
        from GNN.aeg_tk import load_workspace, working_state
        from GNN.aeg_tk_studies import bounded_input
        from GNN.output_files import new_output

        with TemporaryDirectory() as scratch:
            original = Path(scratch) / "input.raw"
            initial = (DEMO / "psse/three_bus.raw").read_bytes()
            original.write_bytes(initial)
            case = load_workspace(original)
            before = working_state(case)
            case.update_properties("load:330:L1", name="East plant", values={"q_mvar": 22.5})
            current = working_state(case)
            self.assertNotEqual(before, current)
            derived = Path(scratch) / "working.aegcase"
            with new_output(derived) as target:
                target.write_bytes(save_case(case))
            self.assertEqual(current, working_state(load_workspace(derived)))
            self.assertEqual(original.read_bytes(), initial)
            with self.assertRaises(ValueError):
                bounded_input(original, 3)


@unittest.skipUnless(
    tk is not None and os.getenv("AEGLAB_TEST_TK") == "1",
    "Set AEGLAB_TEST_TK=1 on a workstation with an interactive Tk display",
)
class DesktopWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        from GNN.aeg_tk import Desktop, load_workspace

        self.root = tk.Tk()
        self.app = Desktop(self.root, load_workspace(DEMO / "psse/three_bus.raw"))
        self.root.update()

    def tearDown(self) -> None:
        self.app.pool.shutdown()
        self.root.destroy()

    def test_drawing_double_click_opens_correct_load_and_applies(self) -> None:
        canvas = self.app.drawing
        item = next(i for i in canvas.find_withtag("uid=load:330:L1") if canvas.type(i) == "polygon")
        coords = canvas.coords(item)
        x, y = round(sum(coords[::2]) / 3), round(sum(coords[1::2]) / 3)
        for t in (120, 200):
            canvas.event_generate("<Motion>", x=x, y=y)
            canvas.event_generate("<ButtonPress-1>", x=x, y=y, time=t)
            canvas.event_generate("<ButtonRelease-1>", x=x, y=y, time=t + 10)
        self.root.update()
        editor = next(child for child in self.root.winfo_children() if isinstance(child, tk.Toplevel))
        self.assertIn("load:330:L1", editor.title())
        box = editor.winfo_children()[0]
        load = next(
            widget
            for widget in box.winfo_children()
            if isinstance(widget, ttk.Entry) and widget.get() == "60.0"
        )
        load.delete(0, "end")
        load.insert(0, "62.5")
        actions = next(widget for widget in box.winfo_children() if isinstance(widget, ttk.Frame))
        next(b for b in actions.winfo_children() if b.cget("text") == "Apply to working case").invoke()
        self.assertEqual(self.app.ws.property_values("load:330:L1")["p_mw"], 62.5)

    def test_specialist_events_use_matching_inputs_and_invalidate_results(self) -> None:
        from GNN.aeg_tk_studies import Specialist

        def run_now(job, done, *args):
            done(job())

        with patch.object(self.app, "work", side_effect=run_now):
            emt = Specialist(self.app, "EMT")
            self.assertEqual(len(emt.model.data), 4)
            emt.fields["scenario"].set("Add pulse")
            emt.calculate()
            self.assertGreater(len(emt.rows), 100)
            self.assertEqual(emt.report["source_pulse"]["source"], "V1")
            emt.fields["level"].set("42")
            self.assertIsNone(emt.report)
            original = dict(emt.sources)
            with self.assertRaises(ValueError):
                emt.load_files((DEMO / "psse/three_bus.dyr",))
            self.assertEqual(emt.sources, original)
            emt.destroy()
            fault = Specialist(self.app, "Short circuit")
            with patch(
                "tkinter.filedialog.askopenfilename",
                return_value=str(DEMO / "formats/aspen_fault_example.flt"),
            ):
                fault.flt()
            chooser = next(w for w in fault.winfo_children() if isinstance(w, tk.Toplevel))
            next(w for w in chooser.winfo_children() if isinstance(w, ttk.Button)).invoke()
            fault.calculate()
            self.assertAlmostEqual(fault.rows.iloc[0].rms_ka, 1.66517388, places=6)
            self.assertFalse(fault.report["event_file"]["settings_edited"])
            fault.destroy()
            dynamics = Specialist(self.app, "Dynamics")
            with patch("tkinter.filedialog.askopenfilename", return_value=str(DEMO / "psse/three_bus.idv")):
                dynamics.dynamic_event()
            self.assertEqual(dynamics.event_source["name"], "three_bus.idv")
            self.assertIn("330", dynamics.fields["bus"].get())
            with TemporaryDirectory() as work:
                event_file = Path(work) / "timed.py"
                event_file.write_text(
                    "import psspy\npsspy.run(0,1.,0,1,0)\n"
                    "psspy.dist_bus_fault(330,1,0.,[0.,-1e6])\n"
                    "psspy.run(0,1.1,0,1,0)\npsspy.dist_clear_fault(1)\npsspy.run(0,12.,0,1,0)\n"
                )
                with patch("tkinter.filedialog.askopenfilename", return_value=str(event_file)):
                    dynamics.dynamic_event()
                self.assertEqual(dynamics.event_source["name"], "timed.py")
                event_file.write_text("raise RuntimeError('never execute a selected file')")
                with (
                    patch("tkinter.filedialog.askopenfilename", return_value=str(event_file)),
                    self.assertRaises(ValueError),
                ):
                    dynamics.dynamic_event()
                self.assertEqual(dynamics.fields["bus"].get(), "330")
            dynamics.destroy()
