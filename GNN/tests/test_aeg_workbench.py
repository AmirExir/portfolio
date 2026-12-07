"""Regression checks for AEGLab's source-aligned editing, navigation and study GUI."""
from __future__ import annotations

import json
from pathlib import Path
from GNN.tests.desk_navigation import go_to
import unittest

from streamlit.testing.v1 import AppTest

from GNN.aeg_case import load_demo
from GNN.aeg_studies import StudyLimits
from GNN.aeg_workspace import Workspace
from GNN.network_plot import AC_BUS_COLORS, network_figure


PAGE = Path(__file__).resolve().parents[1] / "pages" / "7_AEGLab.py"


class WorkspaceTests(unittest.TestCase):
    def test_parallel_circuits_and_uncapped_growth(self):
        ws = Workspace(load_demo("activsg2000"))
        ws.execute("focus_branch", equipment_id="branch:1493")
        self.assertEqual(ws.visible, {5346, 5375})
        ws.execute("grow")
        self.assertGreater(len(ws.visible), 2)
        before = ws.visible
        ws.execute("all")
        self.assertEqual(tuple(map(len, ws.diagram())), (2000, 3206))
        ws.execute("shrink")
        self.assertEqual(ws.visible, before)
        ws.execute("append", equipment_id="bus:1001")
        self.assertIn(1001, ws.visible)
        with self.assertRaisesRegex(ValueError, "Unknown equipment"):
            ws.execute("focus", equipment_id="branch:bogus")

    def test_branch_and_terminal_switch_have_distinct_flags(self):
        ws = Workspace(load_demo("cigre_mv"))
        switches = ws.case.equipment[ws.case.equipment.pp_table.eq("switch")]
        item = switches[~switches.in_service].iloc[0]
        uid = item.branch_id
        ws.execute("focus", equipment_id=item.equipment_id)
        self.assertEqual(ws.focus_branch, uid)
        _, before = ws.diagram()
        self.assertEqual(before.set_index("branch_id").at[uid, "status"], "Open switch")
        ws.execute("set_service", equipment_id=item.equipment_id, in_service=True)
        ws.execute("run_ac")
        self.assertEqual(ws.report["edits"], {item.equipment_id: True})
        self.assertTrue(ws.active(uid))
        self.assertFalse(ws.case.net.switch.at[item.pp_index, "closed"])
        ws.execute("undo_edit")
        self.assertIsNone(ws.report)
        self.assertEqual(ws.edits, {})

    def test_colors_loading_annotations_and_report_invalidation(self):
        ws = Workspace(load_demo("ieee24"))
        ws.execute("all")
        ws.set_limits(StudyLimits(low_pu=1.01, high_pu=1.02, thermal_percent=20.))
        ws.execute("run_ac")
        self.assertEqual(ws.report["status"], "converged")
        self.assertGreater(ws.report["summary"]["high_buses"], 0)
        self.assertGreater(ws.report["summary"]["low_buses"], 0)
        self.assertGreater(ws.report["summary"]["overloaded_branches"], 0)
        self.assertIn("pu", ws.execute("violations", kind="low"))
        self.assertIn("%", ws.execute("violations", kind="thermal"))
        b, br = ws.diagram()
        fig = network_figure(b, br, center_bus=ws.focus_bus, focused_branch=None, geographic=False, labels=True)
        traces = {t.name: t for t in fig.data}
        self.assertEqual(traces["Low"].marker.color, AC_BUS_COLORS["Low"])
        self.assertEqual(traces["High"].marker.color, AC_BUS_COLORS["High"])
        self.assertTrue(all(t.endswith("%") for t in traces["Branch loading"].text))
        self.assertIn("Overloaded", traces)
        ws.execute("run_contingencies", outages=["line:0"])
        self.assertEqual(set(ws.reports), {"Base case", "N−1 · line:0"})
        ws.execute("run_contingencies", outages=["line:1"])
        self.assertEqual(set(ws.reports), {"Base case", "N−1 · line:1"})
        ws.set_service("line:0", False)
        self.assertEqual(ws.reports, {})
        self.assertIsNone(ws.selected_report)


def widget(items, label):
    return next(element for element in items if element.label == label)

def open_workspace(timeout: int, case: str | None = None) -> AppTest:
    """Enter through the real multipage app so the test exercises Streamlit route discovery."""
    app = AppTest.from_file(str(PAGE.parents[1] / "app_streamlit_gnn_powergrid.py"), default_timeout=timeout)
    if case is not None:
        app.query_params["case"] = case
    app.run()
    return app.switch_page("pages/7_AEGLab.py").run()


class GuiTests(unittest.TestCase):
    def test_open_library_case_through_dialog(self):
        app = open_workspace(60)
        widget(app.button, "Open study files").click().run()
        self.assertEqual(widget(app.radio, "File selection").value, "Steady-state cases")
        self.assertEqual({d.proto.label for d in app.get("download_button")
                          if d.proto.label.startswith("Example")}, {"Example RAW file"})
        self.assertEqual([u.proto.label for u in app.get("file_uploader")], ["Open a case file"])
        widget(app.radio, "File selection").set_value("All supported files").run()
        self.assertEqual({d.proto.label for d in app.get("download_button")
                          if d.proto.label.startswith("Example")}, {"Example RAW file", "Example dynamics file"})
        widget(app.selectbox, "Network model").select("raw3").run()
        widget(app.button, "Open library case").click().run()
        self.assertEqual(app.session_state.aeg_workspace.case.case_id, "raw3")
        self.assertFalse(app.session_state.aeg_open_dialog)
        self.assertFalse(app.error or app.exception)

    def test_cancel_open_preserves_native_and_background_working_cases(self):
        from GNN.aeg_open_study import NetlistDocument

        app = open_workspace(60)
        ws = app.session_state.aeg_workspace
        ws.set_service("line:0", False)
        source = (PAGE.parents[1] / "demo" / "emt" / "series_energization.cir").read_bytes()
        doc = NetlistDocument("example.cir", source)
        app.session_state.aeg_native_document = doc
        app.run()
        widget(app.button, "Open case").click().run()
        self.assertTrue(any("1 unsaved network change" in w.value for w in app.warning))
        self.assertTrue(widget(app.button, "Open uploaded case").disabled)
        widget(app.selectbox, "Network model").select("raw3").run()
        widget(app.button, "Cancel").click().run()
        self.assertFalse(app.session_state.aeg_open_dialog)
        self.assertEqual(app.session_state.aeg_native_document, doc)
        self.assertEqual(app.session_state.aeg_workspace.edits, {"line:0": False})
        self.assertFalse(app.error or app.exception)

    def test_equipment_row_opens_diagram_and_edit_requires_new_solve(self):
        app = open_workspace(60, "ieee24")
        go_to(app, "Equipment")
        widget(app.selectbox, "Equipment table").select("Branches").run()
        widget(app.text_input, "Filter IDs, names or terminal buses").set_value("line:10").run()
        self.assertEqual(app.dataframe[0].value.equipment_id.tolist(), ["line:10"])
        widget(app.button, "Take out of service").click().run()
        self.assertTrue(next(f.value for f in app.dataframe if "source_in_service" in f.value).source_in_service.iloc[0])
        self.assertFalse(next(f.value for f in app.dataframe if "working_in_service" in f.value).working_in_service.iloc[0])
        widget(app.button, "Open on diagram").click().run()
        self.assertEqual(app.session_state.aeg_section, "One-line & atlas")
        ws = app.session_state.aeg_workspace
        self.assertEqual(ws.focus_branch, "line:10")
        self.assertEqual(len(ws.visible), 2)
        widget(app.button, "Grow one hop").click().run()
        self.assertGreater(len(ws.visible), 2)
        widget(app.button, "Run AC power flow").click().run()
        self.assertIn("Base case", ws.reports)
        go_to(app, "Study results")
        self.assertEqual(sum(b.proto.label.startswith("Download ") for b in app.get("download_button")), 3)
        self.assertIn("Voltage (pu)", next(f.value for f in app.dataframe if len(f.value) == 24))
        widget(app.button, "Undo last change").click().run()
        self.assertIsNone(ws.report)
        self.assertFalse({"Download buses CSV", "Download branches CSV", "Download complete study JSON"}
                         & {b.proto.label for b in app.get("download_button")})
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

    def test_base_and_outage_selection_atlas_assistant_and_upload_entry(self):
        app = open_workspace(90, "mv_oberrhein")
        widget(app.radio, "Drawing").set_value("Geographic atlas").run()
        widget(app.button, "Whole case").click().run()
        self.assertEqual(widget(app.radio, "Drawing").value, "Geographic atlas")
        self.assertEqual(len(app.session_state.aeg_workspace.visible), 320)
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertEqual(spec["layout"]["mapbox"]["style"], "open-street-map")
        widget(app.button, "Run AC power flow").click().run()
        go_to(app, "Contingencies")
        widget(app.multiselect, "Outage equipment IDs").select("line:0").run()
        widget(app.button, "Run selected contingencies").click().run()
        go_to(app, "Study results")
        self.assertEqual(app.session_state.aeg_section, "Study results")
        self.assertEqual(widget(app.selectbox, "Displayed study").value, "N−1 · line:0")
        widget(app.selectbox, "Displayed study").select("Base case").run()
        self.assertEqual(app.session_state.aeg_workspace.report["scenario"], "base")
        go_to(app, "Study assistant")
        app.chat_input[0].set_value("show bus 8").run()
        self.assertEqual(app.session_state.aeg_workspace.visible, {8})
        go_to(app, "Dynamics")
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        widget(app.button, "Open case").click().run()
        uploader = next(u.proto for u in app.get("file_uploader") if u.proto.label == "Open a case file")
        companions = next(u.proto for u in app.get("file_uploader") if u.proto.label == "Companion models and libraries")
        self.assertIn(".raw", uploader.type)
        self.assertIn(".m", uploader.type)
        self.assertNotIn(".f90", uploader.type)
        self.assertIn(".f90", companions.type)
        self.assertFalse(app.exception)
