"""Regression coverage of source-aligned network data, terminal signs and an actual Streamlit bus view."""
from dataclasses import replace
from io import BytesIO
import unittest

import pandas as pd
from streamlit.runtime.pages_manager import PagesManager
from streamlit.testing.v1 import AppTest
from unittest.mock import patch

from GNN.tests.desk_navigation import drawing_spec, record_table
from GNN.aeg_case import load_demo
from GNN.aeg_network_tables import bus_terminals, matching_records, network_sheet, spreadsheet_csv
from GNN.aeg_workspace import Workspace
from GNN.one_line_meters import MeterLayers, branch_meter, bus_meter


class NetworkDeskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ws = Workspace(load_demo("raw3"))

    def test_inventory_csv_retains_negative_power_and_treats_names_as_text(self) -> None:
        table = pd.DataFrame([{"name": " =1+1", "terminal_mw": -60.5}])
        exported = pd.read_csv(BytesIO(spreadsheet_csv(table)))
        self.assertEqual(exported.name[0], "' =1+1")
        self.assertEqual(exported.terminal_mw[0], -60.5)
        self.assertEqual(table.name[0], " =1+1")

    def test_full_data_sheet_tracks_study_and_omits_invalid_values(self) -> None:
        ws = self.ws
        self.assertTrue(network_sheet(ws, "Buses").voltage_kv.isna().all())
        self.assertTrue(network_sheet(ws, "Branches").loading_percent.isna().all())
        ws.set_limits(replace(ws.limits, post_rating="emergency"))
        ws.execute("run_ac")
        bus = network_sheet(ws, "Buses").set_index("bus_id").loc[330]
        self.assertAlmostEqual(bus.voltage_kv, 115 * 0.99699052, places=5)
        self.assertAlmostEqual(bus.angle_degree, next(r["angle_degree"] for r in ws.report["buses"] if r["bus_id"] == 330))
        plotted, _ = ws.diagram()
        self.assertIn(f"∠ {bus.angle_degree:+.2f}°", bus_meter(plotted[plotted.bus_id.eq(330)].iloc[0], True, MeterLayers(angle=True)))
        circuits = network_sheet(ws, "Branches")
        self.assertEqual(len(matching_records(circuits, "101:205")), 2)
        self.assertTrue(matching_records(circuits, ".*").empty)
        at_load = bus_terminals(circuits, 330).iloc[0]
        self.assertEqual(at_load.remote_bus, 205)
        self.assertAlmostEqual(at_load.terminal_mw, -60)
        self.assertAlmostEqual(at_load.terminal_mvar, -18 + 5 * bus.vm_pu**2, places=6)
        local_buses, local_branches = ws.bus_diagram(330)
        self.assertEqual(set(local_buses.bus_id), {205, 330})
        self.assertEqual(list(local_branches.branch_id), ["transformer:205:330:T1"])
        self.assertEqual(ws.visible, {101, 205, 330})
        ws.execute("run_contingencies", outages=["line:101:205:A"])
        lines = network_sheet(ws, "Branches").set_index("equipment_id")
        self.assertTrue(lines.at["line:101:205:A", "working_in_service"])
        self.assertEqual(lines.at["line:101:205:A", "thermal_status"], "Out of service")
        self.assertTrue(pd.isna(lines.at["line:101:205:A", "loading_percent"]))
        self.assertEqual(lines.at["line:101:205:B", "rating_type"], "emergency")
        self.assertEqual(lines.at["line:101:205:B", "rating_mva"], 60.)
        ws.execute("run_contingencies", outages=["transformer:205:330:T1"])
        isolated = network_sheet(ws, "Buses").set_index("bus_id").loc[330]
        self.assertEqual(isolated.voltage_status, "Unsupplied")
        self.assertTrue(isolated[["vm_pu", "voltage_kv", "angle_degree"]].isna().all())
        ws.set_service("line:101:205:A", False)
        self.assertTrue(network_sheet(ws, "Buses").angle_degree.isna().all())

    def test_spreadsheet_opens_selected_bus_and_grows_real_one_line(self) -> None:
        source = """
import streamlit as st
from GNN.aeg_case import load_demo
from GNN.aeg_workspace import Workspace
from GNN.aeg_network_desk import bus_view, network_view
if 'ws' not in st.session_state:
    st.session_state.ws = Workspace(load_demo('raw3'))
    st.session_state.ws.execute('run_ac')
if st.session_state.get('aeg_pending_section') == 'Bus view':
    bus_view(st.session_state.ws)
else:
    network_view(st.session_state.ws)
"""
        with patch.object(PagesManager, "uses_pages_directory", False):
            app = AppTest.from_string(source, default_timeout=30).run()
            app.text_input[0].set_value("VALLEY").run()
            self.assertEqual(list(record_table(app).bus_id), [330])
            next(b for b in app.button if b.label == "Bus view").click().run()
            self.assertEqual(next(b.value for b in app.selectbox if b.label == "Inspect bus"), 330)
            self.assertIn("114.654 kV", [m.value for m in app.metric])
            next(b for b in app.button if b.label == "Inspect bus 205").click().run()
            self.assertEqual(next(b.value for b in app.selectbox if b.label == "Inspect bus"), 205)
            next(b for b in app.button if b.label == "Open local one-line").click().run()
            self.assertEqual(app.session_state.ws.visible, {101, 205, 330})
            self.assertFalse(app.error or app.exception)

    def test_explorer_limits_rows_to_drawing_without_changing_case_or_extent(self) -> None:
        ws = self.ws
        ws.set_service("line:101:205:A", False)
        ws.execute("focus_branch", equipment_id="line:101:205:B")
        with patch.object(PagesManager, "uses_pages_directory", False):
            app = AppTest.from_string("""
import streamlit as st
from GNN.aeg_network_desk import network_view
network_view(st.session_state.ws)
""", default_timeout=30)
            app.session_state.ws = ws
            app.run()
            self.assertEqual(len(record_table(app)), 3)
            next(t for t in app.toggle if t.label == "In view").set_value(True).run()
            self.assertEqual(set(record_table(app).bus_id), {101, 205})
            next(t for t in app.radio if t.label == "Network data table").set_value("Branches").run()
            self.assertEqual(set(record_table(app).equipment_id), {"line:101:205:A", "line:101:205:B"})
            app.text_input[0].set_value("330").run()
            self.assertTrue(record_table(app).empty)
            next(t for t in app.toggle if t.label == "In view").set_value(False).run()
            self.assertEqual(record_table(app).equipment_id.tolist(), ["transformer:205:330:T1"])
            self.assertEqual(ws.visible, {101, 205})
            self.assertFalse(ws.active("line:101:205:A"))
            self.assertIsNone(ws.report)
            self.assertFalse(app.error or app.exception)

    def test_working_case_predictions_align_with_source_and_expire_on_change(self) -> None:
        from GNN.aeg_gnn import screen_working_case
        from GNN.aeg_network_desk import _add_predictions

        ws = Workspace(load_demo("cigre_mv"))
        ws.execute("all")
        screen = screen_working_case(ws, "voltage", "cpu")
        meta = screen.metadata
        ws.reports["Base case"] = screen.ac_report
        ws.selected_report = "Base case"
        script = """
from GNN.aeg_network_desk import network_view
import streamlit as st
network_view(st.session_state.ws)
"""
        with patch.object(PagesManager, "uses_pages_directory", False):
            app = AppTest.from_string(script, default_timeout=30)
            app.session_state.ws = ws
            app.session_state.aeg_gnn_result = screen
            config = (meta["working_case_sha256"], "voltage", "cpu", True, meta["model_sha256"])
            app.session_state.aeg_gnn_configuration = config
            app.session_state.aeg_meter_gnn_voltage = True  # Set by the graph workspace's open-on-one-line action.
            app.run()
            self.assertFalse(app.exception or app.warning)
            self.assertTrue(next(t.value for t in app.toggle if t.label == "GNN labels"))
            lookup = screen.rows.set_index("equipment_id").gnn_estimate
            row = record_table(app).iloc[0]
            self.assertAlmostEqual(row["GNN voltage (pu)"], lookup.at[f"bus:{int(row.bus_id)}"])
            figure = drawing_spec(app)
            self.assertTrue(any("GNN " in str(trace.get("text", "")) for trace in figure["data"]))
            next(t for t in app.toggle if t.label == "GNN labels").set_value(False).run()
            figure = drawing_spec(app)
            self.assertFalse(any("GNN " in str(trace.get("text", "")) for trace in figure["data"]))
            ws.execute("run_contingencies", outages=[str(ws.case.branches.iloc[0].branch_id)])
            app.run()
            self.assertNotIn("GNN voltage (pu)", record_table(app))
            ws.selected_report = "Base case"
            app.session_state.aeg_gnn_configuration = (*config[:-1], "different checkpoint")
            app.run()
            self.assertNotIn("GNN voltage (pu)", record_table(app))
            app.session_state.aeg_gnn_configuration = config
            load_id = ws.case.equipment.loc[ws.case.equipment.pp_table.eq("load"), "equipment_id"].iloc[0]
            ws.set_service(load_id, False)
            app.run()
            self.assertNotIn("GNN labels", [t.label for t in app.toggle])
            self.assertNotIn("GNN voltage (pu)", record_table(app))
        thermal = screen_working_case(ws, "thermal", "cpu", verify_ac=False)
        buses, branches = ws.diagram()
        self.assertIsNone(_add_predictions(buses, "Buses", thermal))
        _add_predictions(branches, "Branches", thermal)
        expected = thermal.rows.set_index("equipment_id").gnn_estimate
        for _, line in branches.iterrows():
            estimate = expected.get(line.branch_id)
            labels = branch_meter(line, MeterLayers(gnn=True), parallel=False)
            if pd.notna(estimate):
                self.assertAlmostEqual(line["GNN loading (%)"], estimate)
                self.assertEqual(labels, (f"GNN {estimate:.1f}% load",))
            else:
                self.assertEqual(labels, ())
