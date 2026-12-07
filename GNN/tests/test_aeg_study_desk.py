"""Study-scoped file routing, solver outputs and engineering views in AEGLab."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.runtime.pages_manager import PagesManager
from streamlit.testing.v1 import AppTest

from GNN.aeg_case import load_demo
from GNN.aeg_contingency_file import read_contingencies
from GNN.aeg_free_emt import circuit_topology
from GNN.aeg_open_study import open_study
from GNN.aeg_rlc import DEMO, read_netlist
from GNN.aeg_specialist import RECORDED, checked_trace

RAW = (Path(__file__).resolve().parents[1] / "demo/psse/three_bus.raw").read_bytes()
CON = b"CONTINGENCY 'West to East A'\nOPEN BRANCH FROM BUS 205 TO BUS 101 CKT 'A'\nEND\nEND\n"
CSV = b"contingency,equipment_id\nWest to East A,line:101:205:A\n"
CODE = """
import streamlit as st
from GNN.aeg_open_study import open_study
from GNN.aeg_study_desk import study_workspace
from GNN.tests.test_aeg_study_desk import RAW, CON
if "aeg_workspace" not in st.session_state:
    ws, group = open_study("three_bus.raw", [("three_bus.raw", RAW), ("study.con", CON)])
    st.session_state.aeg_workspace = ws
    st.session_state.aeg_model_set = group
study_workspace(st.session_state.aeg_workspace, st.session_state.get("test_section", "Contingencies"))
"""


class StudyFileTests(unittest.TestCase):
    def test_outage_file_matches_reversed_terminals_and_exact_source_circuit(self):
        ws, group = open_study("three_bus.raw", [("three_bus.raw", RAW), ("study.con", CON)])
        self.assertEqual(ws.contingency_set.definitions, (("West to East A", "line:101:205:A"),))
        self.assertEqual(ws.contingency_set.sha256, sha256(CON).hexdigest())
        self.assertEqual(ws.contingency_set.case_sha256, group.records[0]["sha256"])
        self.assertEqual(read_contingencies(ws.case, "study.csv", CSV).definitions, ws.contingency_set.definitions)

    def test_outage_file_refuses_partial_or_ambiguous_events_and_missing_ids(self):
        case = load_demo("raw3")
        for source in (CON.replace(b"'A'", b"'X'"), CON.replace(b"END\nEND", b"OPEN BRANCH FROM BUS 101 TO BUS 205 CKT B\nEND"),
                       CON.replace(b"END\nEND", b""), b"CONTINGENCY foo\nEND\n", b"END\n" + CON):
            with self.subTest(source=source), self.assertRaises(ValueError):
                read_contingencies(case, "bad.con", source)
        for source in (CSV.replace(b"A,line:", b"A,unknown:"), CSV + CSV.splitlines(True)[1],
                       CSV.replace(b"equipment_id", b"wrong"), CSV + b"bad,extra,column"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                read_contingencies(case, "bad.csv", source)
        with self.assertRaisesRegex(ValueError, "no original circuit IDs"):
            read_contingencies(load_demo("ieee24"), "bad.con", CON)

    def test_schematic_matches_netlist_terminal_order(self):
        circuit = read_netlist(DEMO.read_bytes())
        schematic = circuit_topology(circuit)
        for part in circuit.elements:
            self.assertIn(f'"node:{part.positive}" -> "part:{part.name}"', schematic)
            self.assertIn(f'"part:{part.name}" -> "node:{part.negative}"', schematic)
        self.assertIn("ground", schematic)

    def test_contingency_name_and_source_attach_only_to_newly_solved_selection(self):
        actions = CSV + b"West to East B,line:101:205:B\n"
        ws, _ = open_study("study.raw", [("study.raw", RAW), ("planned.csv", actions)])
        chosen, other = (uid for _, uid in ws.contingency_set.definitions)
        ws.execute("run_ac")
        ws.execute("run_contingencies", outages=[other])
        previous = ws.report
        ws.execute("run_contingencies", outages=[chosen], contingency_set=ws.contingency_set)
        self.assertEqual(ws.report["contingency_definition"]["name"], "West to East A")
        self.assertNotIn("contingency_definition", ws.reports["Base case"])
        self.assertNotIn("contingency_definition", previous)
        with self.assertRaisesRegex(ValueError, "must occur"):
            ws.execute("run_contingencies", outages=["bus:330"], contingency_set=ws.contingency_set)
        self.assertEqual(ws.report["outage"], chosen)

    def test_recorded_dynamic_channels_match_the_source_files_and_initial_ac(self):
        report = json.loads((RECORDED / "three_bus.json").read_bytes())
        dyr = (RECORDED.parent / "psse" / "three_bus.dyr").read_bytes()
        self.assertEqual((report["case_sha256"], report["dyr_sha256"]), (sha256(RAW).hexdigest(), sha256(dyr).hexdigest()))
        data = gzip.decompress((RECORDED / "three_bus.csv.gz").read_bytes())
        trace = checked_trace(report, data)
        self.assertEqual(len(trace), 1447)
        for bus in report["initial_ac"]["buses"]:
            self.assertAlmostEqual(trace[f"bus_{bus['bus_id']}_va_deg"].iat[0], bus["angle_degree"], places=4)
        for col, channel in report["state_channels"].items():
            if channel["quantity"] == "Rotor speed":
                self.assertAlmostEqual(trace[col].iat[0], 1)
                self.assertGreater(trace[col].max() - trace[col].min(), 1e-3)
        report["state_channels"]["absent_channel"] = {"quantity": "Rotor angle"}
        with self.assertRaisesRegex(ValueError, "channel inventory"):
            checked_trace(report, data)


class StudyGuiTests(unittest.TestCase):
    @contextmanager
    def desk(self, section: str):
        with patch.object(PagesManager, "uses_pages_directory", False):
            app = AppTest.from_string(CODE, default_timeout=30)
            app.session_state.test_section = section
            yield app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)

    def test_named_outage_run_carries_file_identity_and_selected_scenario(self):
        with self.desk("Contingencies") as app:
            self.assertEqual(app.radio[0].value, "Contingency file")
            next(b for b in app.button if b.label == "Run selected contingencies").click().run()
            ws = app.session_state.aeg_workspace
            self.assertEqual(ws.report["outage"], "line:101:205:A")
            self.assertEqual(ws.report["contingency_definition"]["sha256"], sha256(CON).hexdigest())
            self.assertTrue(any("Solve status" in t.value.columns for t in app.dataframe))
            next(b for b in app.button if b.label == "View outage one-line").click().run()
            self.assertEqual(app.session_state.aeg_pending_section, "One-line & atlas")

    def test_emt_has_connectivity_before_solve_and_waveforms_afterwards(self):
        with self.desk("EMT") as app:
            self.assertTrue(app.get("graphviz_chart"))
            next(b for b in app.button if b.label == "Run free EMT").click().run()
            self.assertTrue(app.get("plotly_chart"))
            self.assertIn("Download EMT waveforms (CSV)", [b.proto.label for b in app.get("download_button")])

    def test_dynamics_changes_quantity_and_requires_matching_fault_for_recording(self):
        with self.desk("Dynamics") as app:
            next(r for r in app.radio if r.label == "Dynamics study model").set_value("Three-bus RAW and DYR example").run()
            next(r for r in app.radio if r.label == "Output quantity").set_value("Rotor angle").run()
            plot = json.loads(app.get("plotly_chart")[0].proto.spec)
            self.assertEqual(plot["layout"]["yaxis"]["title"]["text"], "Rotor angle (°)")
            self.assertIn("bus 101", plot["data"][0]["name"])
            self.assertEqual(len(plot["layout"]["shapes"]), 1)
            self.assertTrue(any(h.value == "Recorded three-bus result" for h in app.subheader))
            next(s for s in app.selectbox if s.label == "Fault bus").set_value(101).run()
            self.assertFalse(app.get("plotly_chart"))

    def test_fault_chart_contains_solver_phase_current_magnitudes_and_angles(self):
        with self.desk("Short circuit") as app:
            next(b for b in app.button if b.label == "Run short circuit").click().run()
            traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
            self.assertEqual([r["name"] for r in traces], ["Phase A", "Phase B", "Phase C"])
            self.assertAlmostEqual(traces[0]["r"][1], 1.66517388, places=7)
            self.assertEqual(len({round(r["theta"][1]) for r in traces}), 3)
