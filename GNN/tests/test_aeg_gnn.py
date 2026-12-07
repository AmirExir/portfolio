"""Same-dispatch, compute-device and contract regression tests for AEGLab's GNN panel."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from GNN.aeg_case import load_demo
from GNN.aeg_gnn import available_devices, compatibility, screen_working_case, working_id
from GNN.aeg_workspace import Workspace
from GNN.gnn_comparison import compare_alerts
from GNN.public_feeder import input_graphs, load_public_feeder
from GNN.residual_screen import load_screen, predict_values
from GNN.tests.test_aeg_workbench import open_workspace, widget

MODELS = Path(__file__).resolve().parents[1] / "demo" / "feeder"


class WorkingGnnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case = load_demo("mv_oberrhein")

    def setUp(self) -> None:
        self.ws = Workspace(self.case)
        self.patch_dir = patch("GNN.aeg_gnn.screen_directory", return_value=MODELS)
        self.patch_dir.start()
        self.addCleanup(self.patch_dir.stop)

    def test_source_model_criteria_and_edit_contracts(self) -> None:
        ws = self.ws
        ws.execute("set_service", equipment_id="line:0", in_service=False)
        self.assertIn("line:0", compatibility(ws))
        with self.assertRaisesRegex(ValueError, "line:0"):
            screen_working_case(ws, "thermal", "cpu")
        ws.execute("undo_edit")
        self.assertIsNone(compatibility(ws))
        ws.case = replace(ws.case, source_sha256="a" * 64)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            screen_working_case(ws, "voltage", "cpu")
        ws.case = replace(ws.case, case_id="ieee14")
        self.assertIn("no working-case", compatibility(ws))
        ws.case = self.case
        with self.assertRaisesRegex(ValueError, "unavailable"):
            screen_working_case(ws, "voltage", "no-device")
        altered = deepcopy(ws.case.net)
        altered.trafo.at[altered.trafo.index[0], "sn_mva"] *= 1.1
        ws.case = replace(ws.case, net=altered)
        with self.assertRaisesRegex(ValueError, "trafo table"):
            screen_working_case(ws, "thermal", "cpu")

    def test_live_comparison_respects_equipment_mask_and_zero_support(self) -> None:
        actual = pd.Series([True, True, False, False, None], dtype="boolean")
        predicted = pd.Series([True, False, True, False, None], dtype="boolean")
        counts = compare_alerts(predicted, actual)
        self.assertEqual([counts.detected, counts.false_alerts, counts.missed, counts.in_range], [1] * 4)
        self.assertEqual((counts.accuracy, counts.violation_f1), (0.5, 0.5))
        no_violations = actual[3:]
        self.assertEqual(compare_alerts(no_violations, no_violations).accuracy, 1)
        self.assertIsNone(compare_alerts(no_violations, no_violations).violation_f1)
        self.assertIsNone(compare_alerts(actual.iloc[:0], actual.iloc[:0]).accuracy)
        with self.assertRaisesRegex(ValueError, "monitoring scope"):
            compare_alerts(predicted.fillna(False), actual)
        with self.assertRaisesRegex(ValueError, "boolean"):
            compare_alerts(predicted.astype("Float64"), actual)

    def test_featured_dispatch_drives_verified_feeder_and_network_view(self) -> None:
        app = open_workspace(60, case="ieee24")
        app.radio(key="aeg_work_area").set_value("Graph learning").run()
        app.radio(key="aeg_graph_study").set_value("Feeder dispatch").run()
        self.assertEqual(widget(app.number_input, "Operating-point seed").value, 1803)
        self.assertEqual(widget(app.number_input, "Scenario index").value, 195)
        widget(app.button, "Run feeder screen").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("58 detected · 1 false alarms · 0 missed" in c.value and
                            "violation F1 0.991" in c.value for c in app.caption))
        result = app.session_state.feeder_result
        self.assertEqual((len(result), result.training_run_split.iloc[0]), (318, "test"))
        peak = result.loc[result.ac_loading_percent.idxmax()]
        self.assertEqual(peak.entity_id, "trafo:66")
        self.assertAlmostEqual(peak.ac_loading_percent, 131.2194, places=3)
        widget(app.toggle, "Show screened network").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertIn("Display extent", [r.label for r in app.radio])
        self.assertEqual(app.session_state.aeg_workspace.case.case_id, "ieee24")

    def test_exact_edited_state_and_independent_ac_reference(self) -> None:
        ws = self.ws
        old_id = working_id(ws)
        source = float(ws.case.net.load.p_mw.iloc[0])
        uid = f"load:{ws.case.net.load.index[0]}"
        ws.set_parameters(uid, {"p_mw": source + 0.75})
        ws.set_limits(replace(ws.limits, high_pu=1.0, min_kv_exclusive=0.5))
        self.assertNotEqual(old_id, working_id(ws))
        actual = screen_working_case(ws, "voltage", "cpu")
        feeder = load_public_feeder("mv_oberrhein")
        feeder.net.load.at[feeder.net.load.index[0], "p_mw"] = source + 0.75
        graph = input_graphs(feeder, "control")["voltage"]
        model, _ = load_screen(MODELS / "mv_oberrhein-voltage.gmodel")
        control = predict_values(model, graph.x, graph.edge_index, graph.physics_estimate, graph.feature_names)
        np.testing.assert_allclose(actual.rows.gnn_estimate, control, rtol=0, atol=1e-8)
        ws.execute("run_ac")
        expected = {r["equipment_id"]: r for r in ws.report["buses"]}
        records = [expected[uid] for uid in actual.rows.equipment_id]
        np.testing.assert_allclose(actual.rows.ac_value, [r["vm_pu"] for r in records], atol=1e-10)
        self.assertEqual(actual.rows.ac_violation.sum(), sum(r["voltage_status"] == "High" or
                                                            r["voltage_status"] == "Low" for r in records))
        self.assertTrue(actual.rows.ac_violation[~actual.rows.monitored].isna().all())
        self.assertEqual(ws.case.net.load.p_mw.iloc[0], source)
        self.assertEqual(actual.metadata["setpoint_edits"], ws.parameters)
        self.assertEqual(actual.metadata["gnn_device"], "cpu")

    def test_packaged_cigre_and_failed_verification(self) -> None:
        ws = Workspace(load_demo("cigre_mv"))
        result = screen_working_case(ws, "thermal", "cpu")
        self.assertEqual(len(result.rows), 14)
        self.assertEqual(result.metadata["ac_status"], "converged")
        self.assertTrue(np.isfinite(result.rows.ac_value).all())
        with patch("GNN.aeg_gnn.solve_case", return_value={"status": "failed", "solver": {}, "diagnostics": ["failed"]}):
            result = screen_working_case(ws, "voltage", "cpu")
        self.assertNotIn("ac_value", result.rows)
        self.assertEqual(result.metadata["ac_status"], "failed")

    def test_workspace_controls_render_verified_results_and_clear_after_edits(self) -> None:
        app = open_workspace(60, case="ieee24")
        app.radio(key="aeg_work_area").set_value("Graph learning").run()
        app.button(key="aeg_gnn_demo_mv_oberrhein").click().run()
        ws = app.session_state.aeg_workspace
        self.assertFalse(app.exception)
        app.button(key="aeg_gnn_run").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        table = next(f.value for f in app.dataframe if "AC (pu)" in f.value)
        self.assertEqual(len(table), 320)
        self.assertEqual(ws.selected_report, "Base case")
        self.assertIn("Download predictions CSV", [b.proto.label for b in app.get("download_button")])
        app.selectbox(key="aeg_gnn_target").set_value("thermal").run()
        app.button(key="aeg_gnn_run").click().run()
        app.button(key="aeg_gnn_open_prediction").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.aeg_section, "One-line & atlas")
        self.assertEqual(app.session_state.aeg_gnn_result.metadata["target"], "thermal")
        app.radio(key="aeg_work_area").set_value("Graph learning").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="aeg_gnn_target").value, "thermal")
        self.assertTrue(any("AC (%)" in f.value for f in app.dataframe))
        ws.set_parameters(f"load:{ws.case.net.load.index[0]}", {"p_mw": 0.75})
        app.run()
        self.assertFalse(any("AC (%)" in f.value for f in app.dataframe))
        ws.set_service("line:0", False)
        app.run()
        self.assertNotIn("Run GNN on working case", [b.label for b in app.button])
        self.assertTrue(any("line:0" in message.value for message in app.info))

    @unittest.skipUnless(torch.backends.mps.is_available() or torch.cuda.is_available(), "GPU runtime unavailable")
    def test_actual_accelerator_matches_cpu_for_both_targets(self) -> None:
        for target in ("thermal", "voltage"):
            cpu = screen_working_case(self.ws, target, "cpu")
            for device in available_devices().keys() - {"cpu"}:
                with self.subTest(target=target, device=device):
                    gpu = screen_working_case(self.ws, target, device, verify_ac=False)
                    self.assertEqual(torch.device(gpu.metadata["gnn_device"]).type, device)
                    self.assertNotIn("ac_value", gpu.rows)
                    np.testing.assert_allclose(gpu.rows.gnn_estimate, cpu.rows.gnn_estimate,
                                               rtol=0, atol=5e-5 if target == "thermal" else 5e-7)
                    np.testing.assert_array_equal(gpu.rows.gnn_violation, cpu.rows.gnn_violation)


if __name__ == "__main__":
    unittest.main()
