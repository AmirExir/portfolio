"""Exercise the native hourly study through its widgets and real background AC worker."""
from __future__ import annotations

import csv
import io
import json
import os
from threading import Event
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import tkinter as tk
except ImportError:
    tk = None


@unittest.skipUnless(tk is not None and os.getenv("AEGLAB_TEST_TK") == "1",
                     "Set AEGLAB_TEST_TK=1 with an interactive Tk display")
class DesktopInterconnectionTests(unittest.TestCase):
    def setUp(self) -> None:
        from GNN.aeg_case import load_demo
        from GNN.aeg_tk import Desktop, working_state
        from GNN.aeg_tk_interconnection import InterconnectionWindow
        from GNN.aeg_workspace import Workspace

        self.root = tk.Tk()
        self.app = Desktop(self.root, Workspace(load_demo("raw3")))
        self.before = working_state(self.app.ws)
        self.app.interconnection()
        self.window = next(w for w in self.root.winfo_children() if isinstance(w, InterconnectionWindow))
        self.root.update()

    def tearDown(self) -> None:
        self.app.pool.shutdown()
        self.root.destroy()

    def wait_for_study(self) -> None:
        deadline = time.monotonic() + 90
        while self.app.running:
            self.assertLess(time.monotonic(), deadline)
            self.root.update()
            time.sleep(.025)
        self.root.update()

    def test_hour_outage_relief_drawing_and_outputs(self) -> None:
        from GNN.aeg_tk import working_state

        window = self.window
        self.assertEqual(window.bus.get(), "330")
        self.assertNotIn("dispatch", window.study_inputs())
        with TemporaryDirectory() as tmp:
            profile = Path(tmp, "demand.csv")
            profile.write_text("hour,background_factor,project_fraction\n1,1,1\n")
            with patch("tkinter.filedialog.askopenfilename", return_value=str(profile)):
                window.open_csv()
            self.assertIn("demand.csv", window.profile_name.get())
            window.outages.selection_set(window.outage_ids.index("line:101:205:A"))
            with patch("tkinter.messagebox.showerror") as errors:
                window.calculate()
                self.assertTrue(self.app.running)
                self.wait_for_study()
                errors.assert_not_called()
                self.assertEqual(len(window.report["rows"]), 2)
                self.assertGreater(window.report["schedule"][0]["curtailment_mw"], 0)
                window.state_grid.tree.selection_set("1")
                self.root.update()
                self.assertIn("line:101:205:A", window.selected_info.get())
                self.assertIn("transformer:205:330:T1", window.constraints.data.equipment_id.tolist())
                window.open_snapshot()
                self.wait_for_study()
                self.assertIn("line:101:205:A", window.drawing_ws.selected_report)
                self.assertIsNone(self.app.ws.report)
                self.assertTrue(window.drawing.find_withtag("uid=transformer:205:330:T1"))
                window.branch.set("transformer:205:330:T1")
                window.increase.set("100")
                window.run_upgrade()
                self.wait_for_study()
                errors.assert_not_called()
                self.assertIn("rating_sensitivity", window.upgrade["metadata"])
            self.assertTrue(window.timeline.find_all())
            window.prices["flex_usd_per_mwh"].set("150")
            window.prices["storage_installed_usd"].set("20000")
            window.prices["stored_energy_usd_per_mwh"].set("30")
            window.prices["upgrade_installed_usd"].set("34567")
            window.compare_costs()
            self.assertEqual(len(window.cost_grid.data), 3)
            self.assertEqual(set(window.cost_grid.data.status), {"Estimated"})
            path = Path(tmp, "result.json")
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(path)):
                window.export()
                with self.assertRaises(FileExistsError):
                    window.export()
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["metadata"]["bus_id"], 330)
            self.assertEqual(saved["cost_comparison"]["user_inputs"]["upgrade_installed_usd"], 34567)
            capture = []
            with patch.object(self.app, "write_output", side_effect=lambda data, *_: capture.append(data)):
                window.export(csv=True)
            self.assertEqual(len(list(csv.DictReader(io.StringIO(capture[0].decode())))), 2)
        self.assertEqual(working_state(self.app.ws), self.before)
        window.mw.set("42")
        self.assertIsNone(window.report)
        self.assertIsNone(window.upgrade)
        self.assertIsNone(window.drawing_ws)
        self.assertEqual(len(window.schedule.data), 0)
        self.assertIn("disabled", window.json.state())

    def test_invalid_file_and_working_case_change(self) -> None:
        window = self.window
        profile = window.profile
        with TemporaryDirectory() as tmp:
            bad = Path(tmp, "bad.csv")
            bad.write_text("hour,background_factor,project_fraction\n2,1,1\n")
            with patch("tkinter.filedialog.askopenfilename", return_value=str(bad)), self.assertRaises(ValueError):
                window.open_csv()
        self.assertIs(window.profile, profile)
        self.app.ws.set_parameters("load:330:L1", {"p_mw": 70})
        with self.assertRaisesRegex(ValueError, "working case changed"):
            window.calculate()
        self.assertFalse(self.app.running)

    def test_cancel_between_hourly_solves(self) -> None:
        from tkinter import ttk
        gate = Event()
        completed = []

        def job(progress) -> None:
            progress(0, 2, "Starting state")
            gate.wait(timeout=5)
            progress(1, 2, "Checking state")

        self.app.work(job, completed.append, "Testing interruption", self.window, track_progress=True)
        busy = next(w for w in self.window.winfo_children() if isinstance(w, tk.Toplevel))
        next(w for w in busy.winfo_children() if isinstance(w, ttk.Button)).invoke()
        gate.set()
        self.wait_for_study()
        self.assertEqual(completed, [])
        self.assertIn("cancelled", self.app.status.get())

    def test_intact_feeder_hour_compares_gnn_and_ac(self) -> None:
        from tkinter import ttk
        from GNN.aeg_case import load_demo
        from GNN.aeg_tk_interconnection import InterconnectionWindow
        from GNN.aeg_workspace import Workspace

        self.window.destroy()
        self.app.replace(Workspace(load_demo("cigre_mv")))
        self.app.interconnection()
        window = next(w for w in self.root.winfo_children() if isinstance(w, InterconnectionWindow))
        window.mw.set("0.1")
        window.set_profile([dict(hour=1, background_factor=1.0, project_fraction=1.0)], "Single hour")
        with patch("tkinter.messagebox.showerror") as errors:
            window.calculate()
            self.wait_for_study()
            errors.assert_not_called()
            self.assertNotIn("disabled", window.model_check.state())
            window.model_check.invoke()
            chooser = next(w for w in window.winfo_children() if isinstance(w, tk.Toplevel))
            devices = next(w for w in chooser.winfo_children() if isinstance(w, ttk.Combobox))
            devices.set("CPU")
            next(w for w in chooser.winfo_children() if isinstance(w, ttk.Button)).invoke()
            self.wait_for_study()
            errors.assert_not_called()
            self.assertEqual(set(window.checks[1, None]["targets"]), {"voltage", "thermal"})
            self.assertIn("F1", window.learned.get())

    def test_texas_gnn_before_ac_and_geographic_verification(self) -> None:
        from GNN.aeg_case import load_demo
        from GNN.aeg_tk_interconnection import InterconnectionWindow
        from GNN.aeg_workspace import Workspace

        self.window.destroy()
        ws = Workspace(load_demo("activsg2000"))
        self.app.replace(ws)
        window = InterconnectionWindow(self.app)
        bus = int(window.bus.get())
        self.assertEqual(bus, 2132)
        self.assertEqual(window.mw.get(), "24")
        self.assertEqual(len(window.profile), 1)
        self.assertEqual(window.study_inputs()["dispatch"], "fixed")
        self.assertEqual(window.study_inputs()["outages"], ["branch:1"])
        window.texas_year()
        self.assertEqual(len(window.profile), 8760)
        self.assertIn("8,760 distinct", window.profile_name.get())
        window.set_profile([dict(hour=1, background_factor=1.0, project_fraction=.5),
                            dict(hour=2, background_factor=1.0, project_fraction=1.0)], "Two hours")
        window.mw.set("1")
        timeline = window.gnn_timeline
        self.assertIsNotNone(timeline)
        with patch.object(window, "choose_device", side_effect=lambda label, action: action("cpu")), \
             patch("tkinter.messagebox.showerror") as errors:
            timeline.start()
            self.wait_for_study()
            errors.assert_not_called()
            self.assertEqual(timeline.report["summary"]["scored_states"], 4)
            self.assertEqual(len(timeline.grid_view.data), 4)
            self.assertIsNone(window.report)
            self.assertIsNone(window.drawing_ws)
            selected = timeline.grid_view.selected()
            predicted = timeline.report["alert_bus_sets"][int(selected.alert_set)]
            self.assertEqual(len(predicted), selected.alert_buses)
            self.assertEqual(timeline.selection_text.get(),
                             ", ".join(map(str, predicted)) if predicted else "No bus crossed the voltage alert threshold.")
            with patch.object(self.app, "write_output") as writer:
                timeline.export()
                saved = json.loads(writer.call_args.args[0])
            self.assertEqual(saved["summary"]["device"], "cpu")
            self.assertEqual(saved["metadata"]["bus_id"], bus)
            self.assertEqual(timeline.sample_hours.get(), "2")
            self.assertEqual(timeline.seed.get(), "2026")
            self.assertIn("disabled", timeline.save_sample.state())
            timeline.verify_sample.invoke()
            self.assertTrue(self.app.running)
            self.wait_for_study()
            errors.assert_not_called()
            metrics = timeline.audit_report["summary"]
            self.assertEqual(metrics["attempted_states"], 4)
            self.assertEqual(metrics["accepted_states"] + metrics["rejected_states"], 4)
            self.assertIn("Sampled 2 of 2 hours", timeline.audit_summary.get())
            self.assertIn("Intact-prior baseline F1", timeline.audit_summary.get())
            with patch.object(self.app, "write_output") as writer:
                timeline.save_sample.invoke()
                self.assertEqual(json.loads(writer.call_args.args[0]), timeline.audit_report)
            timeline.seed.set("42")
            self.assertIsNone(timeline.audit_report)
            self.assertIn("disabled", timeline.save_sample.state())
            with self.assertRaisesRegex(ValueError, "current sample"):
                timeline.export_audit()
            timeline.sample_hours.set("1.5")
            with self.assertRaisesRegex(ValueError, "whole numbers"):
                timeline.audit()
            timeline.confirm()
            self.wait_for_study()
            errors.assert_not_called()
            self.assertIn(f"Hour {int(selected.hour)}", window.drawing_ws.selected_report)
            with patch.object(self.app, "write_output") as writer:
                window.export_snapshot()
            snapshot = json.loads(writer.call_args.args[0])
            self.assertEqual(snapshot["interconnection_hour"], int(selected.hour))
            self.assertEqual(snapshot["case_id"], "activsg2000")
            self.assertEqual(snapshot["outage"], selected.outage)
            candidate = snapshot["gnn_candidate"]
            self.assertEqual(candidate["source_profile_hour"], int(selected.hour))
            self.assertEqual(candidate["selected_input"], window.profile[int(selected.hour) - 1])
            self.assertEqual(candidate["alert_buses"], predicted)
            self.assertEqual(candidate["screen_started_utc"], saved["metadata"]["started_utc"])
            for key in ("checkpoint_sha256", "cutoff", "dispatch"):
                self.assertEqual(candidate[key], saved["metadata"][key])
            self.assertEqual(len(snapshot["buses"]), 2000)
        window.map_kind.set("Geographic atlas")
        window.switch_map()
        self.root.update()
        self.assertEqual(len(window.atlas.buses), 2000)
        self.assertEqual(len(window.atlas.branches), len(ws.case.branches))
        self.assertTrue(window.atlas.find_withtag(f"uid=bus:{bus}"))
        overlay = window.atlas.find_withtag("gnn_alert")
        self.assertEqual({window.atlas.gettags(item)[0] for item in overlay},
                         {f"uid=bus:{uid}" for uid in predicted})
        self.assertEqual(len(window.atlas.find_withtag("project")), 1)
        window.inspect_equipment(f"bus:{bus}")
        self.assertIn("pu", window.map_status.get())
        window.atlas.zoom(1.5)
        self.assertEqual(window.atlas.magnification, 1.5)
        self.assertIsNone(ws.report)
        window.pf.set("0.98")
        self.assertIsNone(timeline.report)
        self.assertIsNone(window.drawing_ws)
        self.assertFalse(window.atlas.find_withtag("gnn_alert"))
        self.assertIn("disabled", timeline.save.state())
        self.assertIn("disabled", timeline.verify_sample.state())

    def test_texas_dispatch_follows_candidates_audit_and_hourly_network(self) -> None:
        from GNN.aeg_case import load_demo
        from GNN.aeg_dispatch import source_limit_message
        from GNN.aeg_tk_interconnection import InterconnectionWindow
        from GNN.aeg_workspace import Workspace

        self.window.destroy()
        self.app.replace(Workspace(load_demo("activsg2000")))
        window = InterconnectionWindow(self.app)
        window.outages.selection_clear(0, "end")
        window.set_profile([dict(hour=1, background_factor=1.015, project_fraction=1.)], "High demand")
        timeline = window.gnn_timeline
        with patch.object(window, "choose_device", side_effect=lambda label, action: action("cpu")), \
             patch("tkinter.messagebox.showerror") as errors:
            timeline.start()
            self.wait_for_study()
            timeline.audit()
            self.wait_for_study()
            timeline.confirm()
            self.wait_for_study()
            errors.assert_not_called()
            fixed = window.drawing_ws.report
            self.assertEqual((fixed["dispatch"], fixed["status"]), ("fixed", "converged"))
            violation = fixed["source_limit_violations"][0]
            warning = source_limit_message(violation)
            self.assertIn("MW", warning)
            self.assertIn(warning, window.map_status.get())
            self.assertIn("Mvar", window.map_status.get())
            self.assertIn(warning, timeline.audit_summary.get())
            window.inspect_equipment("bus:2132")
            self.assertIn(warning, window.map_status.get())

            window.dispatch.set("headroom")
            self.assertIsNone(timeline.report)
            self.assertIsNone(timeline.audit_report)
            self.assertIsNone(window.drawing_ws)
            self.assertIn("disabled", window.snapshot_export.state())
            timeline.start()
            self.wait_for_study()
            self.assertEqual(timeline.report["metadata"]["dispatch"], "headroom")
            timeline.audit()
            self.wait_for_study()
            self.assertEqual(timeline.audit_report["metadata"]["dispatch"], "headroom")
            self.assertEqual(timeline.audit_report["summary"]["fully_accepted_hours"], 1)
            timeline.confirm()
            self.wait_for_study()
            candidate = window.drawing_ws.report
            self.assertEqual(candidate["gnn_candidate"]["dispatch"], "headroom")
            self.assertEqual(candidate["dispatch"], "headroom")
            self.assertEqual(candidate["gnn_candidate"]["schedule_sha256"],
                             candidate["dispatch_summary"]["schedule_sha256"])
            self.assertIn(f"{candidate['dispatch_summary']['change_mw']:+.3f} MW", window.map_status.get())
            self.assertNotIn(warning, window.map_status.get())

            window.calculate()
            self.wait_for_study()
            self.assertEqual(window.report["metadata"]["dispatch"], "headroom")
            window.open_snapshot()
            self.wait_for_study()
            errors.assert_not_called()
            snapshot = window.drawing_ws.report
            self.assertNotIn("gnn_candidate", snapshot)
            self.assertEqual(snapshot["dispatch"], "headroom")
            self.assertEqual(snapshot["dispatch_summary"]["schedule_sha256"],
                             candidate["dispatch_summary"]["schedule_sha256"])
            window.dispatch.set("fixed")
            self.assertIsNone(window.report)
            self.assertIsNone(timeline.report)
            self.assertIsNone(window.drawing_ws)
