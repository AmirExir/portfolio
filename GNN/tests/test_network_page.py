"""Exercise source identity, screen decisions and interactive network inspection."""
from __future__ import annotations

from importlib.util import find_spec
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from GNN.grid_atlas_style import BASEMAP_STYLE
from GNN.network_explorer import load_network, neighborhood
from GNN.network_plot import network_figure, screen_values
from GNN.tests.test_aeg_workbench import widget

PROJECT = Path(__file__).resolve().parents[1]
APP = PROJECT / "app_streamlit_gnn_powergrid.py"


class NetworkPlotTests(unittest.TestCase):
    def test_unconfirmed_gnn_alert_remains_visible_without_ac_measurements(self) -> None:
        view = neighborhood(load_network("activsg2000"), 5375)
        buses = view.buses.copy()
        buses["GNN alert"] = buses.bus_id.eq(5375)
        fig = network_figure(buses, view.branches, center_bus=5375, focused_branch=None,
                             geographic=True, labels=False, project_bus=True)
        traces = {trace.name: trace for trace in fig.data}
        self.assertEqual(list(traces["GNN voltage alert"].customdata), [5375])
        self.assertNotIn("AC at GNN alert", traces)
        self.assertEqual(list(traces["Project bus"].text), ["POI 5375"])

    def test_thermal_reference_acceptance_case_and_source_order(self) -> None:
        rows = pd.DataFrame({
            "source_case_sha256": "h", "verification_status": "accepted", "matpower_branch_row_1based": [4, 1, 2, 3],
            "source_rate_a_mva": [120, 130, 100, 100], "gnn_alarm": [True, True, False, False],
            "verified_ac_thermal_violation": [True, False, True, False], "verified_ac_loading_percent": [105, 95, 101, 96],
            "uncalibrated_gnn_violation_score": [1, 1, 0, 0], "dc_estimated_loading_percent": [106, 97, 98, 90],
            "dc_physical_alarm": [True, False, False, False], "dc_validation_alarm": [True, True, True, False]})
        key, scored = screen_values(rows, "transmission_thermal", "h")
        self.assertEqual(key, "branch_id")
        self.assertEqual(list(scored.Screen.items()), [("branch:4", "Detected violation"), ("branch:1", "False alert"),
                                                       ("branch:2", "Missed violation"), ("branch:3", "In range")])
        self.assertEqual(scored.loc["branch:4", "AC max terminal MVA"], 126)
        rejected = rows.assign(verification_status="outside_slack_capability")
        _, unverified = screen_values(rejected, "transmission_thermal", "h")
        self.assertEqual(unverified.loc["branch:2", "Screen"], "No GNN alert")
        self.assertFalse(any(col.startswith("AC ") for col in unverified))
        with self.assertRaisesRegex(ValueError, "source case"):
            screen_values(rows, "transmission_thermal", "wrong")

    def test_schematic_retains_parallel_circuits_and_opening(self) -> None:
        model = load_network("activsg2000", opened_branch_row=1493)
        view = neighborhood(model, 5375)
        fig = network_figure(view.buses, view.branches, center_bus=5375, focused_branch="branch:1493",
                             geographic=False, labels=True)
        traces = {trace.name: trace for trace in fig.data}
        self.assertEqual(traces["Sampled open"].line.dash, "dash")
        hovers = next(trace for trace in fig.data if trace.hovertemplate == "%{text}<extra></extra>")
        self.assertEqual(len(hovers.text), len(view.branches))
        midpoints = {t.split(" · ")[0]: xy for t, xy in zip(hovers.text, zip(hovers.x, hovers.y))}
        self.assertNotEqual(midpoints["branch:889"], midpoints["branch:890"])
        self.assertIn("Bus 5375 → bus 5346", next(t for t in hovers.text if t.startswith("branch:1493 ·")))


class NetworkPageTests(unittest.TestCase):
    def test_case_navigation_whole_network_and_geography(self) -> None:
        with patch.dict(os.environ, {"GNN_STUDY_DIR": str(PROJECT / "demo")}):
            app = AppTest.from_file(str(APP), default_timeout=40).run()
            self.assertEqual(app.radio(key="aeg_work_area").value, "Network")
            app.switch_page("pages/5_Network_explorer.py").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual([m.value for m in app.metric], ["2,000", "3,206", "0"])
            widget(app.radio, "Display extent").set_value("Whole network").run()
            widget(app.radio, "Diagram coordinates").set_value("Geographic map").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual([len(frame.value) for frame in app.dataframe], [2000, 3206])
            spec = json.loads(app.get("plotly_chart")[0].proto.spec)
            self.assertEqual(spec["layout"]["mapbox"]["style"], BASEMAP_STYLE)
            self.assertTrue(any(t["type"] == "scattermapbox" for t in spec["data"]))

    @unittest.skipUnless(find_spec("pandapower"), "requires optional GNN/requirements-ac.txt")
    def test_verified_line_open_handoff_and_focus_on_missed_violation(self) -> None:
        with patch.dict(os.environ, {"GNN_STUDY_DIR": str(PROJECT / "demo")}):
            app = AppTest.from_file(str(APP), default_timeout=90).run()
            app.switch_page("pages/3_Transmission_screen.py").run()
            widget(app.selectbox, "Study condition").select("line-open")
            widget(app.checkbox, "Verify against AC power flow").check()
            widget(app.button, "Run transmission screen").click().run()
            self.assertFalse(app.error)
            self.assertEqual(app.radio(key="aeg_work_area").value, "Graph learning")
            widget(app.toggle, "Show screened network").set_value(True).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(widget(app.selectbox, "Source branch").value, "branch:1493")
            branches = app.dataframe[1].value
            opened = branches[branches["Study status"] == "Sampled open"]
            self.assertEqual(opened[["Branch ID", "From bus", "To bus"]].values.tolist(), [["branch:1493", 5375, 5346]])
            widget(app.selectbox, "Locate by").select("Screen result").run()
            self.assertFalse(app.error)
            bus_id = next(box.value for box in app.selectbox if box.label == "Center bus")
            buses = app.dataframe[0].value.set_index("Bus ID")
            self.assertEqual(buses.at[bus_id, "Screen"], "Missed violation")
            self.assertTrue(np.isfinite(buses.at[bus_id, "AC voltage (pu)"]))

    @unittest.skipUnless(find_spec("pandapower"), "requires optional GNN/requirements-ac.txt")
    def test_feeder_thermal_shows_source_switches_and_actual_results(self) -> None:
        with patch.dict(os.environ, {"GNN_SCREEN_DIR": str(PROJECT / "demo" / "feeder")}):
            app = AppTest.from_file(str(APP), default_timeout=90).run()
            app.switch_page("pages/1_Feeder_screen.py").run()
            widget(app.selectbox, "Physical screen checkpoint").select("mv_oberrhein-thermal.gmodel")
            widget(app.checkbox, "Verify against AC power flow").check()
            widget(app.button, "Run feeder screen").click().run()
            self.assertFalse(app.error)
            app.switch_page("pages/5_Network_explorer.py").run()
            widget(app.radio, "Display extent").set_value("Whole network").run()
            widget(app.radio, "Diagram coordinates").set_value("Geographic map").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            buses, branches, switches = [frame.value for frame in app.dataframe]
            self.assertEqual((len(buses), len(branches), len(switches)), (320, 324, 322))
            open_ids = set(switches.loc[~switches.Closed, "Branch ID"])
            self.assertEqual(open_ids, set(branches.loc[branches["Study status"].eq("Open switch"), "Branch ID"]))
            scored = branches[branches["AC loading (% rated current)"].notna()]
            self.assertEqual(len(scored), 318)
            self.assertTrue(open_ids.isdisjoint(scored["Branch ID"]))
            self.assertIn("Band intersects violation", scored)
            self.assertEqual(branches["Map geometry"].eq("Source line geometry").sum(), 180)


if __name__ == "__main__":
    unittest.main()
