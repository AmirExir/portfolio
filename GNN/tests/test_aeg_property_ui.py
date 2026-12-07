"""Working-copy property dialogs and source-identified selections in Streamlit."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from GNN.aeg_casefile import open_case, save_case
from GNN.aeg_pscad_file import open_project
from GNN.tests.desk_navigation import go_to
from GNN.tests.test_aeg_pscad_file import SOURCE

APP = Path(__file__).resolve().parents[1] / "app_gnn_streamlit.py"


def button(app: AppTest, label: str):
    return next(b for b in app.button if b.label == label)


class PropertyDialogTests(unittest.TestCase):
    def test_failure_preserves_case_then_apply_edit_and_reopen(self) -> None:
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params["case"] = "raw3"
        app.run()
        go_to(app, "Equipment")
        ws = app.session_state.aeg_workspace
        app.session_state.aeg_property_request = "generator:205:G2"
        app.run()
        original = ws.property_values("generator:205:G2")
        next(s for s in app.text_input if s.label == "Working name").set_value("Unit East")
        next(s for s in app.number_input if s.label == "Minimum active power (MW)").set_value(100000.)
        button(app, "Apply changes").click().run()
        self.assertTrue(app.error)
        self.assertEqual(ws.property_values("generator:205:G2"), original)
        next(s for s in app.number_input if s.label == "Minimum active power (MW)").set_value(5.)
        button(app, "Apply changes").click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(ws.working_name("generator:205:G2"), "Unit East")
        again = open_case(save_case(ws)).property_values("generator:205:G2")
        self.assertEqual(again["min_p_mw"], 5.)
        self.assertEqual(again["name"], "Unit East")

    def test_pscad_component_dialog_patches_only_a_supported_literal(self) -> None:
        code = """
from GNN.aeg_pscad_ui import project_view
import streamlit as st
project_view(st.session_state.document)
"""
        app = AppTest.from_string(code, default_timeout=20)
        doc = open_project("TestPlant.pscx", SOURCE)
        app.session_state.document = doc
        app.run()
        button(app, "Component properties").click().run()
        self.assertFalse(app.exception)
        edits = [s for s in app.text_input if "Magnitude" in s.label]
        edits[-1].set_value("8.5")
        [b for b in app.button if b.label == "Apply parameter"][-1].click().run()
        self.assertEqual(doc.edits[("Main", 85, "R")], "8.5 [ohm]")
        self.assertFalse(app.exception)
