"""Exercise the real Streamlit entry points and result invalidation on mode change."""
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import streamlit as st
import torch
from streamlit.testing.v1 import AppTest


from GNN.tests.desk_navigation import drawing_spec, go_to


def control(elements, label):
    return next(item for item in elements if item.label == label)


class ApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cold_study_links_open_the_integrated_desktop(self) -> None:
        launcher = Path(__file__).resolve().parents[1] / "app_streamlit_gnn_powergrid.py"
        routes = {
            "1_Feeder_screen.py": "GNN screening", "2_Study_results.py": "Saved reports",
            "3_Transmission_screen.py": "GNN screening", "4_Transmission_thermal.py": "GNN screening",
            "5_Network_explorer.py": "Network explorer", "6_Case_workbench.py": "Vendor cases",
            "7_AEGLab.py": "One-line & atlas",
        }
        for script, section in routes.items():
            with self.subTest(script=script):
                app = AppTest.from_file(str(launcher), default_timeout=60)
                app.switch_page(f"pages/{script}").run()
                self.assertFalse(app.exception or app.error)
                self.assertIn("aeg_work_area", [radio.key for radio in app.radio])
                self.assertEqual(app.session_state.aeg_section, section)

    def test_all_launchers_offer_the_same_title_modes_and_scenarios(self):
        directory = Path(__file__).resolve().parents[1]
        for launcher in ("app_gnn_streamlit.py", "app_streamlit_gnn_powergrid.py",
                         "app_streamlit_gnn_powergrid_GCN_N_2.py"):
            with self.subTest(launcher=launcher):
                with patch("streamlit.set_page_config", wraps=st.set_page_config) as configure:
                    app = AppTest.from_file(str(directory / launcher), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertTrue(drawing_spec(app)["data"])
                self.assertEqual(app.session_state.aeg_section, "One-line & atlas")
                self.assertEqual(app.session_state.aeg_workspace.case.case_id, "mv_oberrhein")
                self.assertFalse(app.sidebar.radio)
                go_to(app, "Training and topology")
                self.assertEqual(configure.call_args.kwargs["page_title"], "AEGLab · Advanced Engineering Graph Lab")
                self.assertIn("Train a graph model", [title.value for title in app.subheader])
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 0)
                self.assertEqual(len(app.warning), 0)
                self.assertEqual(control(app.selectbox, "Classification Mode").options, ["voltage", "thermal"])
                self.assertEqual(control(app.selectbox, "Scenario ID").label, "Scenario ID")
                self.assertEqual(len(control(app.selectbox, "Scenario ID").options), 200)
                self.assertEqual(next(m.value for m in app.metric if m.label == "Classes"), "5")
                control(app.selectbox, "Classification Mode").set_value("thermal").run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 0)
                self.assertEqual(next(m.value for m in app.metric if m.label == "Classes"), "4")
                self.assertFalse(any("alarm_flag" in w.value for w in app.warning))

    def test_interview_link_opens_feeder_dispatch_and_preserves_working_case(self):
        path = Path(__file__).resolve().parents[1] / "app_gnn_streamlit.py"
        app = AppTest.from_file(str(path), default_timeout=60)
        app.query_params["study"] = "feeder"
        app.run()
        self.assertEqual(app.session_state.aeg_graph_study, "Feeder dispatch")
        self.assertTrue(control(app.checkbox, "Verify against AC power flow").value)
        ws = app.session_state.aeg_workspace
        go_to(app, "Equipment")
        self.assertIs(app.session_state.aeg_workspace, ws)
        self.assertEqual(app.session_state.aeg_section, "Equipment")
        self.assertFalse(app.exception or app.error)

    def test_benchmark_works_without_local_runs_and_shows_monthly_support(self):
        path = Path(__file__).resolve().parents[1] / "app_gnn_streamlit.py"
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"GNN_STUDY_DIR": directory}):
            app = AppTest.from_file(str(path), default_timeout=60).run()
            go_to(app, "Benchmarks")
            self.assertFalse(app.error)
            self.assertEqual(next(m.value for m in app.metric if m.label == "AC violations"), "12")
            thermal = app.dataframe[0].value
            self.assertTrue(((thermal["True positives"] == 10) & (thermal["False positives"] == 288)).any())
            model = thermal.loc[thermal["False positives"].eq(288)].iloc[0]
            self.assertAlmostEqual(model["Violation F1"], 20 / (20 + 288 + 2), places=4)
            control(app.selectbox, "Benchmark").set_value("annual_feeder").run()
            self.assertEqual(len(app.get("plotly_chart")), 2)
            self.assertEqual(next(m.value for m in app.metric if m.label == "Evaluated hours"), "8,735")
            control(app.main.radio, "Prediction target").set_value("Thermal").run()
            self.assertEqual(next(m.value for m in app.metric if m.label == "AC violations"), "94,617")
            control(app.selectbox, "Benchmark").set_value("stability").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(next(m.value for m in app.metric if m.label == "Monitored buses"), "6")

    def test_missing_target_stops_the_app_without_substituting_an_alarm(self):
        path = Path(__file__).resolve().parents[1] / "app_streamlit_gnn_powergrid_GCN_N_2.py"
        app = AppTest.from_file(str(path), default_timeout=30).run()
        go_to(app, "Training and topology")
        st.cache_data.clear()
        try:
            with patch("GNN.training_studio.load_csv_graphs", side_effect=ValueError(
                "bus data is missing required columns: voltage_class"
            )):
                app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 1)
            self.assertIn("voltage_class", app.error[0].value)
            self.assertFalse(any(b.label == "Start Training" for b in app.button))
            self.assertEqual(len(app.warning), 0)
        finally:
            st.cache_data.clear()

    def test_training_and_mode_switch_do_not_reuse_stale_results(self):
        path = Path(__file__).resolve().parents[1] / "app_gnn_streamlit.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        go_to(app, "Training and topology")
        control(app.slider, "Epochs per candidate").set_value(10).run()
        control(app.button, "Start Training").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        report = app.session_state["hist_df"].attrs["evaluation"]
        self.assertEqual({key: len(value) for key, value in report["splits"].items()},
                         {"train": 120, "validation": 40, "test": 40})
        downloads = [button.label for button in app.tabs[2].get("download_button")]
        self.assertIn("Download selected model", downloads)
        self.assertIn("Download scenario predictions", downloads)
        self.assertEqual(set(app.tabs[2].selectbox[0].options), set(report["splits"]["test"]))
        expected_accuracy = next(m.value for m in app.metric if m.label == "Accuracy")
        control(app.selectbox, "Scenario ID").set_value("1").run()
        self.assertEqual(next(m.value for m in app.metric if m.label == "Accuracy"), expected_accuracy)
        control(app.selectbox, "Classification Mode").set_value("thermal").run()
        self.assertEqual(len(app.exception), 0)
        self.assertNotIn("hist_df", app.session_state)
        self.assertTrue(any("pre-study availability" in warning.value for warning in app.warning))

    def test_history_selection_is_visible_and_invalidation_follows_checkbox(self) -> None:
        path = Path(__file__).resolve().parents[1] / "app_gnn_streamlit.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        go_to(app, "Training and topology")
        control(app.slider, "Epochs per candidate").set_value(10).run()
        next(w for w in app.checkbox if w.label == "Blend equipment history").check().run()
        control(app.button, "Start Training").click().run()
        self.assertEqual(len(app.error), 0)
        self.assertEqual(len(app.exception), 0)
        report = app.session_state["hist_df"].attrs["evaluation"]
        blend = report["entity_history_blend"]
        shown = next(m for m in app.metric if m.label == "Macro F1")
        self.assertEqual(shown.value, f"{blend['test']['f1_macro']:.2%}")
        self.assertTrue(any("changed-class rows" in element.value for element in app.markdown))
        next(w for w in app.checkbox if w.label == "Blend equipment history").uncheck().run()
        self.assertNotIn("hist_df", app.session_state)

    def test_failed_retry_clears_the_previous_successful_run(self):
        path = Path(__file__).resolve().parents[1] / "app_gnn_streamlit.py"
        app = AppTest.from_file(str(path), default_timeout=60).run()
        go_to(app, "Training and topology")
        control(app.slider, "Epochs per candidate").set_value(10).run()
        control(app.button, "Start Training").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertIn("hist_df", app.session_state)
        with patch("GNN.training_studio.train_gnn_multi_graph", side_effect=RuntimeError("training interrupted")):
            control(app.button, "Start Training").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 1)
        self.assertIn("training interrupted", app.error[0].value)
        for key in ("model", "hist_df", "trained", "training_configuration"):
            self.assertNotIn(key, app.session_state)
        self.assertFalse(any(metric.label == "Accuracy" for metric in app.metric))
        self.assertEqual(len(app.tabs[2].get("download_button")), 0)
        self.assertTrue(any("Start a run" in info.value for info in app.tabs[2].info))


if __name__ == "__main__":
    unittest.main()
