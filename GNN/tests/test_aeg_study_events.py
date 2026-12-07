"""Engineering and UI regressions for independent AC, timed and short-circuit disturbances."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from xml.etree import ElementTree as ET

import numpy as np
from streamlit.testing.v1 import AppTest

from GNN.aeg_dynamic_event import read_idv, read_psse_event
from GNN.aeg_open_study import open_study
from GNN.aeg_rlc import DEMO, read_netlist, run_transient, source_pulse
from GNN.aspen_case import inspect_olx
from GNN.aspen_fault import FaultSpec, solve_olx_fault
from GNN.aspen_flt import read_flt


DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
RAW, DYR, IDV = ((DEMO_DIR / "psse" / f"three_bus.{ext}").read_bytes() for ext in ("raw", "dyr", "idv"))
PY_EVENT = (DEMO_DIR / "psse/three_bus_event.py.txt").read_bytes()
OLX, FLT = ((DEMO_DIR / "formats" / f"aspen_fault_example.{ext}").read_bytes() for ext in ("olx", "flt"))


class EventTests(TestCase):
    def test_psspy_excerpt_and_idv_match_without_executing_python(self) -> None:
        expected = read_idv(IDV, 100., {330})
        _, group = open_study("case.raw", [("case.raw", RAW), ("case.dyr", DYR), ("event.py", PY_EVENT)])
        self.assertEqual(group.names(".py"), ["event.py"])
        self.assertEqual(read_psse_event("event.py", group.data["event.py"], 100., {330}), expected)
        with self.assertRaisesRegex(ValueError, "one dynamic event"):
            open_study("case.raw", [("case.raw", RAW), ("case.dyr", DYR), ("event.py", PY_EVENT), ("event.idv", IDV)])
        with self.assertRaisesRegex(ValueError, "absent from the RAW"):
            open_study("case.raw", [("case.raw", RAW), ("case.dyr", DYR), ("event.py", PY_EVENT.replace(b"330,", b"331,"))])
        for change in (PY_EVENT.replace(b"import psspy", b"import sys"),
                       PY_EVENT.replace(b"import psspy", b"import psspy as sim"),
                       PY_EVENT.replace(b"330, 1", b"bus_id(), 1"),
                       PY_EVENT.replace(b"1.1, 0", b"1+0.1, 0"),
                       PY_EVENT.replace(b"[0.0, -1e6]", b"[False, -1e6]"),
                       PY_EVENT.replace(b"330, 1", b"331, 1"),
                       PY_EVENT.replace(b"psspy.dist_clear_fault", b"psspy.dist_branch_trip"),
                       PY_EVENT.replace(b"psspy.dist_clear_fault(1)", b"ierr = psspy.dist_clear_fault(1)"),
                       PY_EVENT + b"\nraise RuntimeError('code execution is forbidden')\n",
                       PY_EVENT + b"x=1\n"*500):
            with self.subTest(change=change[:80]), self.assertRaises(ValueError):
                read_psse_event("event.py", change, 100., {330})

    def test_ac_and_dynamic_files_retain_their_distinct_study_meanings(self) -> None:
        _, group = open_study("case.raw", [("case.raw", RAW), ("case.dyr", DYR), ("event.idv", IDV)])
        self.assertEqual(group.names(".idv"), ["event.idv"])
        event = read_idv(group.data["event.idv"], 100., {101, 205, 330})
        self.assertEqual((event.bus, event.start_s, event.clear_s, event.stop_s), (330, 1., 1.1, 12.))
        self.assertAlmostEqual(event.xf_pu, 0.0001)
        self.assertAlmostEqual(read_idv(IDV, 50., {330}).xf_pu, 0.00005)
        for source in (IDV + b"BAT_DIST_BRANCH_TRIP 101 205 A\n", IDV.replace(b"330,1", b"333,1"),
                       IDV.replace(b",1.1,", b",0.7,"), IDV.replace(b"-1000000", b"nan"),
                       IDV.replace(b"330,1,0", b"330,2,0"), IDV.replace(b"330,1,0", b"330,,1,0"),
                       IDV.replace(b"BAT_DIST_CLEAR_FAULT 1", b"BAT_DIST_CLEAR_FAULT 2")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                read_idv(source, 100., {330})

    def test_emt_disturbance_adds_signed_finite_edges_to_original_waveform(self) -> None:
        original = DEMO.read_bytes()
        data = source_pulse(original, "V1", 0.003, 0.007, 0.0005, -400.)
        circuit = read_netlist(data)
        self.assertEqual(original, DEMO.read_bytes())
        source = circuit.elements[0]
        t = np.array([0.000525, .002, .003, .00325, .0035, .007, .00725, .0075, .01])
        np.testing.assert_allclose(source.evaluate(t), [500, 1000, 1000, 800, 600, 600, 800, 1000, 1000])
        report, trace = run_transient(circuit)
        self.assertEqual(report["source_sha256"], sha256(data).hexdigest())
        np.testing.assert_allclose(trace["V(source) [V]"], source.evaluate(trace.time_s.to_numpy()), atol=1e-6)
        for args in (("V1", .009, .011, .001, 1.), ("R1", .003, .007, .001, 1.), ("V1", 0., 0.003, 0., 1.)):
            with self.assertRaises(ValueError):
                source_pulse(original, *args)

    def test_flt_maps_bus_name_and_base_kv_then_solves_each_connected_phase(self) -> None:
        doc, _ = open_study("base.olx", [("base.olx", OLX), ("faults.flt", FLT)])
        self.assertEqual([spec.connection for _, spec in doc.faults], ["3PH", "1LG-A"])
        self.assertEqual(doc.manifest[1]["sha256"], sha256(FLT).hexdigest())
        first, ground = [solve_olx_fault(OLX, spec) for _, spec in doc.faults]
        self.assertAlmostEqual(first["phase_currents"][0]["rms_ka"], 1.66517388, places=7)
        self.assertEqual([r["rms_ka"] for r in ground["phase_currents"][1:]], [0., 0.])
        self.assertGreater(ground["phase_currents"][0]["rms_ka"], 0.)
        for changed in (FLT.replace(b"\n\n", b"\n"), FLT.replace(b'"115"', b'"230"'),
                        FLT.replace(b'"DEMO EAST"', b'"OTHER"'), FLT.replace(b'" 0 0 0 0 ', b'" 0 0 4 0 '),
                        FLT.replace(b'" 0 0 0 0 0', b'" 0 0 0 0 1')):
            with self.assertRaises(ValueError):
                read_flt(changed, doc.inventory)

    def test_prefault_outage_removes_exactly_one_parallel_line_from_all_sequences(self) -> None:
        root = ET.fromstring(OLX)
        table = root.find("OLXDBTABLE[@NAME='LINE']")
        extra = deepcopy(table[0])
        for field in extra.iter():
            if field.get("NAME") == "OBJGUID":
                field.set("VALUE", "{00000000-0000-0000-0000-000000000006}")
            if field.get("NAME") in {"LN_CID", "CKTID"}:
                field.set("VALUE", "B")
        table.append(extra)
        table.set("RECCOUNT", "2")
        root.find("OBJCOUNT").attrib.update(COUNT="6", LINE="2")
        source = ET.tostring(root)
        case = inspect_olx(source)
        bus, new_id = case.buses.iloc[1].bus_id, case.branches.iloc[1].branch_id
        for kind in ("3PH", "1LG-A"):
            original = solve_olx_fault(OLX, FaultSpec(bus, kind))
            intact = solve_olx_fault(source, FaultSpec(bus, kind))
            opened = solve_olx_fault(source, FaultSpec(bus, kind, outage_branch_id=new_id))
            self.assertEqual(opened["prefault_outage_line_guid"], new_id)
            self.assertEqual(opened["phase_currents"], original["phase_currents"])
            self.assertGreater(intact["phase_currents"][0]["rms_ka"], opened["phase_currents"][0]["rms_ka"])
        with self.assertRaisesRegex(ValueError, "no in-service"):
            solve_olx_fault(OLX, FaultSpec(bus, outage_branch_id=case.branches.iloc[0].branch_id))

    def test_workspaces_draw_the_selected_event_and_offer_real_inputs(self) -> None:
        app = AppTest.from_string("""
import streamlit as st
from GNN.aeg_open_study import open_study
from GNN.aeg_fault_ui import render_aspen
from GNN.aeg_specialist import _pair
from GNN.tests.test_aeg_study_events import RAW, DYR, IDV, OLX, FLT, PY_EVENT
if st.session_state.get('fault_tab'):
    doc, _ = open_study('demo.olx', [('demo.olx', OLX), ('demo.flt', FLT)])
    render_aspen(doc)
else:
    event = ('demo.py', PY_EVENT) if st.session_state.get('python_event') else ('demo.idv', IDV)
    _, group = open_study('demo.raw', [('demo.raw', RAW), ('demo.dyr', DYR), event])
    _pair(group)
""", default_timeout=50).run()
        self.assertFalse(app.exception or app.error)
        self.assertIn("330", app.get("graphviz_chart")[0].proto.spec)
        self.assertIn("Machine ID", app.dataframe[0].value)
        self.assertFalse(any(x.label == "Fault duration (s)" for x in app.number_input))
        self.assertFalse(any(h.value.startswith("Recorded") for h in app.subheader))
        app.session_state.python_event = True
        app.run()
        self.assertFalse(app.exception or app.error)
        self.assertTrue(any("demo.py" in caption.value for caption in app.caption))
        self.assertIn("330", app.get("graphviz_chart")[0].proto.spec)
        app.session_state.fault_tab = True
        app.run()
        self.assertFalse(app.exception or app.error)
        next(s for s in app.selectbox if s.label == "ASPEN FLT event").set_value("Bus 102 phase A to ground").run()
        next(b for b in app.button if b.label == "Run short circuit").click().run()
        self.assertFalse(app.error or app.exception)
        self.assertEqual([m.value for m in app.metric[1:]], ["0.00000 kA", "0.00000 kA"])

    def test_emt_pulse_gui_runs_the_displayed_circuit_and_clears_stale_waveforms(self) -> None:
        app = AppTest.from_string(
            "from GNN.aeg_free_emt import show_free_emt\nshow_free_emt()", default_timeout=30
        ).run()
        next(r for r in app.radio if r.label == "EMT disturbance").set_value("Timed source pulse").run()
        next(n for n in app.number_input if n.label == "Pulse offset (V)").set_value(-400.).run()
        next(b for b in app.button if b.label == "Run free EMT").click().run()
        self.assertFalse(app.exception or app.error)
        _, report, trace = app.session_state.aeg_emt_rlc_result
        self.assertEqual(report["event"]["offset"], -400.)
        self.assertEqual(report["original_netlist_sha256"], sha256(DEMO.read_bytes()).hexdigest())
        self.assertNotEqual(report["source_sha256"], report["original_netlist_sha256"])
        self.assertIn("V(source) [V]", trace)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        next(n for n in app.number_input if n.label == "Pulse offset (V)").set_value(-300.).run()
        self.assertFalse(app.exception or app.error)
        self.assertFalse(app.get("plotly_chart"))
