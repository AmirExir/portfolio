"""Exercise study-specific help against the shipped guide and working application."""
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from GNN.aeg_help_ui import GUIDE, guide_topics
from GNN.aeg_open_study import NetlistDocument
from GNN.tests.desk_navigation import go_to


APP = Path(__file__).resolve().parents[1] / "app_gnn_streamlit.py"


def element(items, label: str):
    """Find a widget by its visible label as a user would."""
    return next(item for item in items if item.label == label)


class HelpTests(unittest.TestCase):
    def test_direct_case_link_opens_its_requested_study_and_help(self) -> None:
        app = AppTest.from_file(str(APP.parent / "pages" / "7_AEGLab.py"), default_timeout=60)
        app.query_params["case"] = "raw3"
        app.query_params["study"] = "dynamics"
        app.run()
        self.assertEqual(app.session_state.aeg_workspace.case.case_id, "raw3")
        self.assertEqual(app.session_state.aeg_section, "Dynamics")
        element(app.button, "Help").click().run()
        self.assertEqual(element(app.selectbox, "Help topic").value, "Dynamics")

    def test_packaged_guide_matches_every_study_and_vendor(self) -> None:
        topics = guide_topics(GUIDE.read_text(encoding="utf-8"))
        self.assertTrue({"Start here", "Steady state", "Contingencies", "Dynamics", "EMT", "Short circuit",
                         "Graph learning", "PSS®E", "PSCAD", "ASPEN OneLiner", "GE PSLF", "PowerWorld"} <= topics.keys())
        self.assertIn("IDV", topics["PSS®E"].upper())
        self.assertIn("EMTDC", topics["PSCAD"])
        with self.assertRaisesRegex(ValueError, "unique topics"):
            guide_topics("## Study\nFirst\n## Study\nSecond")

    def test_steady_state_help_browses_the_guide_and_preserves_edits(self) -> None:
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.query_params["case"] = "raw3"
        app.run()
        self.assertTrue(any("Steady state" in label for label in app.radio(key="aeg_work_area").options))
        ws = app.session_state.aeg_workspace
        ws.set_service(str(ws.case.branches.branch_id.iloc[0]), False)
        edits = dict(ws.edits)
        self.assertIn("pandapower", element(app.button, "Run AC power flow").proto.help)
        element(app.button, "Help").click().run()
        self.assertEqual(element(app.selectbox, "Help topic").value, "Steady state")
        element(app.selectbox, "Help topic").select("PSS®E").run()
        expected = guide_topics(GUIDE.read_text(encoding="utf-8"))["PSS®E"]
        self.assertIn(expected, [part.value for part in app.markdown])
        element(app.button, "Close help").click().run()
        self.assertIs(app.session_state.aeg_workspace, ws)
        self.assertEqual(ws.edits, edits)
        self.assertNotIn("aeg_help_context", app.session_state)
        self.assertFalse(app.error or app.exception)

    def test_dynamics_and_native_circuit_help_open_their_own_topics(self) -> None:
        for topic in ("Dynamics", "EMT"):
            with self.subTest(topic=topic):
                app = AppTest.from_file(str(APP), default_timeout=60)
                app.query_params["case"] = "raw3"
                app.run()
                if topic == "Dynamics":
                    go_to(app, topic)
                    self.assertIn(".dyr", element(app.button, "Open study files").proto.help)
                else:
                    data = (APP.parent / "demo" / "emt" / "series_energization.cir").read_bytes()
                    app.session_state.aeg_native_document = NetlistDocument("example.cir", data)
                    app.run()
                element(app.button, "Help").click().run()
                self.assertEqual(element(app.selectbox, "Help topic").value, topic)
                self.assertFalse(app.error or app.exception)

    def test_vendor_workspace_help_follows_the_selected_software(self) -> None:
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.query_params["case"] = "raw3"
        app.run()
        go_to(app, "Vendor cases")
        app.radio(key="aeg_vendor_family").set_value("PSCAD").run()
        element(app.button, "Help").click().run()
        self.assertEqual(element(app.selectbox, "Help topic").value, "PSCAD")
        self.assertFalse(app.error or app.exception)
