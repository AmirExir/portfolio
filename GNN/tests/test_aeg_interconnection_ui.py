"""Exercise the interconnection workflow through the public AEGLab Streamlit entry point."""
import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest
from GNN.grid_atlas_style import BASEMAP_STYLE, PUBLIC_ATLAS_URL


APP = Path(__file__).resolve().parents[1] / "pages/7_AEGLab.py"


def widget(items, label: str):
    """Find an interactive control by the label shown to the engineer."""
    return next(item for item in items if item.label == label)


def open_study(case: str = "raw3") -> AppTest:
    """Open a public model directly in the interconnection study."""
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.query_params.update({"case": case, "study": "interconnection"})
    return app.run()


class BrowserInterconnectionTests(unittest.TestCase):
    def test_dispatch_follows_candidate_drawing_and_invalidates_sample(self) -> None:
        app = open_study("activsg2000")
        self.assertEqual(widget(app.radio, "Generator dispatch").value, "fixed")
        widget(app.radio, "Generator dispatch").set_value("headroom").run()
        widget(app.selectbox, "Profile screening device").select("cpu").run()
        widget(app.button, "Run GNN voltage screen").click().run()
        widget(app.button, "Verify sampled hours with AC").click().run()
        self.assertFalse(app.exception or app.error)
        audit = app.session_state.aeg_interconnection_audit[1]
        self.assertEqual(audit["metadata"]["dispatch"], "headroom")
        self.assertEqual(audit["summary"]["fully_accepted_hours"], 1)
        table = next(df.value for df in app.dataframe if "Schedule change (MW)" in df.value.columns)
        self.assertEqual(len(table), 2)
        self.assertGreater(table["Schedule change (MW)"].min(), 24.)
        widget(app.radio, "Review sample").set_value("Missed violations").run()
        widget(app.button, "Verify selected hour with AC").click().run()
        self.assertFalse(app.exception or app.error)
        candidate = app.session_state.aeg_interconnection_candidate[1]["metadata"]["gnn_candidate"]
        snapshot = app.session_state.aeg_interconnection_candidate_snapshot[1]
        self.assertEqual(snapshot["dispatch"], "headroom")
        self.assertEqual(candidate["schedule_sha256"], snapshot["dispatch_summary"]["schedule_sha256"])
        units = next(df.value for df in app.dataframe if "Base setpoint (MW)" in df.value.columns)
        self.assertEqual(units["AC (MW)"].count(), 432)
        widget(app.radio, "Generator dispatch").set_value("fixed").run()
        for name in ("timeline", "audit", "candidate", "candidate_snapshot"):
            self.assertNotIn(f"aeg_interconnection_{name}", app.session_state)
        self.assertNotIn("Verify selected hour with AC", [button.label for button in app.button])
        self.assertFalse(app.get("plotly_chart"))

    def test_sampled_texas_voltage_check_tracks_screen_and_sampling_inputs(self) -> None:
        app = open_study("activsg2000")
        widget(app.selectbox, "Profile screening device").select("cpu").run()
        widget(app.button, "Run GNN voltage screen").click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(widget(app.number_input, "Hours to verify").value, 1)
        self.assertEqual(widget(app.number_input, "Sampling seed").value, 2026)
        widget(app.button, "Verify sampled hours with AC").click().run()
        self.assertFalse(app.exception or app.error)
        audit = app.session_state.aeg_interconnection_audit[1]
        self.assertEqual(audit["summary"]["attempted_states"], 2)
        self.assertEqual(audit["summary"]["accepted_states"], 2)
        self.assertEqual({row["outage"] for row in audit["by_topology"]}, {None, "branch:1"})
        table = next(df.value for df in app.dataframe if "Intact-prior F1" in df.value.columns)
        self.assertEqual(set(table["Network state"]), {"Intact network", "branch:1"})
        download = "Download sample verification (JSON)"
        self.assertIn(download, [item.proto.label for item in app.get("download_button")])
        widget(app.number_input, "Sampling seed").set_value(77).run()
        self.assertNotIn("aeg_interconnection_audit", app.session_state)
        self.assertNotIn(download, [item.proto.label for item in app.get("download_button")])
        widget(app.button, "Verify sampled hours with AC").click().run()
        self.assertFalse(app.exception or app.error)
        widget(app.button, "Run GNN voltage screen").click().run()
        self.assertNotIn("aeg_interconnection_audit", app.session_state)
        self.assertNotIn(download, [item.proto.label for item in app.get("download_button")])

    def test_texas_profile_screens_before_ac_and_changed_horizon_hides_results(self):
        app = open_study("activsg2000")
        self.assertEqual(widget(app.selectbox, "Point of interconnection").value, 2132)
        self.assertEqual(widget(app.number_input, "Proposed peak (MW)").value, 24.)
        self.assertEqual(widget(app.multiselect, "Independent circuit outages").value, ["branch:1"])
        widget(app.selectbox, "Profile screening device").select("cpu").run()
        widget(app.button, "Run GNN voltage screen").click().run()
        self.assertFalse(app.exception or app.error)
        screen = app.session_state.aeg_interconnection_timeline[1]
        self.assertEqual(screen["summary"]["scored_states"], 2)
        self.assertNotIn("aeg_interconnection_result", app.session_state)
        widget(app.selectbox, "Candidate network state").select("branch:1").run()
        widget(app.button, "Verify selected hour with AC").click().run()
        self.assertFalse(app.exception or app.error)
        confirmation = app.session_state.aeg_interconnection_candidate[1]
        self.assertEqual(confirmation["metadata"]["gnn_candidate"]["selected_outage"], "branch:1")
        self.assertEqual(confirmation["metadata"]["gnn_candidate"]["source_profile_hour"], 1)
        atlas = json.loads(app.get("plotly_chart")[-1].proto.spec)
        self.assertEqual(atlas["layout"]["mapbox"]["style"], BASEMAP_STYLE)
        markers = {trace.get("name"): trace for trace in atlas["data"]}
        self.assertIn("POI 2132", markers["Project bus"]["text"])
        self.assertEqual(markers["GNN voltage alert"]["customdata"], markers["AC at GNN alert"]["customdata"])
        self.assertIn("Highest overloads", markers)
        self.assertTrue(any(PUBLIC_ATLAS_URL in item.value for item in app.caption))
        widget(app.radio, "Drawing extent").set_value("Project bus and its circuits").run()
        local = json.loads(app.get("plotly_chart")[-1].proto.spec)
        self.assertGreater(local["layout"]["mapbox"]["zoom"], atlas["layout"]["mapbox"]["zoom"])
        self.assertIn("Project bus", [trace.get("name") for trace in local["data"]])
        widget(app.radio, "Planning map").set_value("One-line").run()
        self.assertFalse(app.exception or app.error)
        drawing = json.loads(app.get("plotly_chart")[-1].proto.spec)
        self.assertFalse(any(trace["type"] == "scattermapbox" for trace in drawing["data"]))
        self.assertNotIn("aeg_interconnection_result", app.session_state)
        widget(app.radio, "Hourly profile").set_value("Synthetic Texas year").run()
        self.assertTrue(any("35,040 baseline and project evaluations" in item.value for item in app.info))
        self.assertNotIn("Download GNN profile screen (JSON)", [b.proto.label for b in app.get("download_button")])

    def test_solve_select_outage_draw_and_invalidate(self):
        app = open_study()
        self.assertEqual(app.session_state.aeg_section, "Interconnection")
        self.assertEqual(widget(app.selectbox, "Point of interconnection").value, 330)
        self.assertNotIn("Run AC power flow", [button.label for button in app.button])
        ws = app.session_state.aeg_workspace
        original_base = ws.report
        outage = "line:101:205:A"
        widget(app.multiselect, "Independent circuit outages").set_value([outage]).run()
        widget(app.button, "Run interconnection study").click().run()
        self.assertFalse(app.exception or app.error)
        _, report = app.session_state.aeg_interconnection_result
        self.assertEqual(report["summary"]["network_states"], 2)
        self.assertEqual(len(report["rows"]), report["summary"]["hours"] * 2)
        widget(app.selectbox, "Network state").select(outage).run()
        self.assertFalse(app.exception or app.error)
        _, snapshot = app.session_state.aeg_interconnection_snapshot
        self.assertEqual(snapshot["outage"], outage)
        self.assertTrue(any(trace.get("name") == "Out of service" for trace in
                            json.loads(app.get("plotly_chart")[-1].proto.spec)["data"]))
        self.assertIs(ws.report, original_base)
        downloads = [item.proto.label for item in app.get("download_button")]
        self.assertIn("Download hourly states (CSV)", downloads)
        self.assertIn("Download complete study (JSON)", downloads)
        widget(app.button, "Run rating sensitivity").click().run()
        self.assertFalse(app.exception or app.error)
        self.assertIn("rating_sensitivity", app.session_state.aeg_interconnection_sensitivity[1]["metadata"])
        widget(app.number_input, "Load curtailment (USD/MWh)").set_value(200.).run()
        self.assertIn("Download cost assumptions and comparison", [b.proto.label for b in app.get("download_button")])
        widget(app.button, "Run interconnection study").click().run()
        self.assertFalse(app.exception or app.error)
        self.assertNotIn("aeg_interconnection_sensitivity", app.session_state)
        widget(app.number_input, "Proposed peak (MW)").set_value(42.).run()
        self.assertNotIn("aeg_interconnection_result", app.session_state)
        self.assertFalse(app.get("plotly_chart"))

    def test_case_open_stays_in_planning(self):
        app = open_study()
        widget(app.button, "Open study files").click().run()
        widget(app.button, "Open library case").click().run()
        self.assertEqual(app.session_state.aeg_section, "Interconnection")
        self.assertFalse(app.session_state.aeg_open_dialog)
        self.assertFalse(app.exception or app.error)

    def test_edit_invalidates_result(self):
        app = open_study()
        widget(app.button, "Run interconnection study").click().run()
        self.assertFalse(app.exception or app.error)
        ws = app.session_state.aeg_workspace
        ws.set_service("line:101:205:A", False)
        app.run()
        self.assertFalse(app.exception or app.error)
        self.assertNotIn("aeg_interconnection_result", app.session_state)
        self.assertFalse(app.get("plotly_chart"))
