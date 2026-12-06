"""Verify editing, independent AC solves and interchange from the same working inputs."""
import gzip
import hashlib
import json
import unittest

import numpy as np

from GNN.aeg_case import _buses, _complete, load_demo, load_upload
from GNN.aeg_casefile import export_raw, open_case, save_case, supports_raw_export
from GNN.aeg_epc_export import export_epc, supports_epc_export
from GNN.aeg_scenario import open_scenario, save_scenario
from GNN.aeg_studies import StudyLimits
from GNN.aeg_sweep import sweep_csv
from GNN.aeg_workspace import Workspace

LOAD = "load:330:L1"
GEN = "generator:205:G2"
SLACK = "generator:101:G1"
LINE = "line:101:205:A"
TX = "transformer:205:330:T1"


class CaseFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ws = Workspace(load_demo("raw3"))

    def test_raw_edit_round_trip_preserves_bytes_and_electrical_solution(self) -> None:
        ws = self.ws
        # Exercise BOM, CRLF and a comment containing a comma. Original bytes must survive.
        raw = b"\xef\xbb\xbf" + export_raw(ws).replace(b"Constant power demand,", b"Source / demand,").replace(b"\n", b"\r\n")
        zipped = gzip.compress(raw, mtime=0)
        ws = Workspace(load_upload("original.raw.gz", zipped))
        self.assertEqual(export_raw(ws), raw)
        ws.execute("run_ac")
        initial = ws.report["buses"][-1]["vm_pu"]
        ws.set_parameters(LOAD, {"p_mw": 76, "q_mvar": 29})
        self.assertIsNone(ws.report)
        ws.set_parameters(GEN, {"p_mw": 30, "vm_pu": 1.04})
        ws.set_parameters(SLACK, {"vm_pu": 1.03})
        ws.set_service(LINE, False)
        ws.set_service("shunt:330:C1", False)
        edited = export_raw(ws)
        expected = raw.replace(b" 60.0, 18.0,", b" 76.0, 29.0,").replace(b"'C1',1,0", b"'C1',0,0")
        expected = expected.replace(b"'G2',25,0,35,-35,1.01", b"'G2',30.0,0,35,-35,1.04")
        expected = expected.replace(b"'G1',35,0,90,-90,1.02", b"'G1',35,0,90,-90,1.03")
        expected = expected.replace(b"'A',.02,.15,.02,50,60,70,0,0,0,0,1,1", b"'A',.02,.15,.02,50,60,70,0,0,0,0,0,1")
        self.assertEqual(edited, expected)
        ws.execute("run_ac")
        self.assertEqual(ws.report["parameters"], ws.parameters)
        self.assertNotAlmostEqual(ws.report["buses"][-1]["vm_pu"], initial, places=4)
        reopened = Workspace(load_upload("working.raw", edited))
        other = open_case(save_case(ws))
        self.assertEqual(other.case.source_data, zipped)
        for copy in (other, reopened):
            self.assertFalse(copy.active(LINE))
            self.assertEqual(copy.editable_values(LOAD), ws.editable_values(LOAD))
            self.assertEqual(copy.editable_values(GEN), ws.editable_values(GEN))
            copy.execute("run_ac")
            self.assertEqual(copy.report["status"], "converged")
            self.assertEqual(copy.report["buses"], ws.report["buses"])
            self.assertEqual(copy.report["branches"], ws.report["branches"])
        self.assertEqual(ws.case.source_sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.ws.editable_values(LOAD), {"p_mw": 60, "q_mvar": 18})

    def test_limits_outage_setpoints_and_undo_are_independent(self) -> None:
        ws = self.ws
        ws.set_limits(StudyLimits(thermal_percent=80))
        ws.set_parameters(LOAD, {"p_mw": 75})
        ws.set_parameters(LOAD, {"q_mvar": 32})
        ws.set_service(LINE, False)
        # A transformer outage leaves all the modified load unsupplied.
        ws.execute("run_contingencies", outages=[TX])
        self.assertEqual(ws.report["summary"]["unsupplied_scheduled_load_mw"], 75)
        self.assertEqual(ws.report["summary"]["unsupplied_scheduled_load_mvar"], 32)
        ws.execute("run_sweep")
        self.assertEqual(ws.sweep_report["parameters"], ws.parameters)
        self.assertIn(b"working_setpoints", sweep_csv(ws.sweep_report))
        self.assertEqual(ws.working_equipment().set_index("equipment_id").at[LOAD, "p_mw"], 75)
        self.assertEqual(ws.change_count, 3)
        other = open_case(save_case(ws))
        self.assertEqual(other.limits, ws.limits)
        self.assertEqual(other.parameters, ws.parameters)
        self.assertEqual(other.edits, ws.edits)
        self.assertEqual(other.case.case_id, "raw3")
        ws.execute("undo_edit")
        self.assertIsNone(ws.sweep_report)
        self.assertTrue(ws.active(LINE))
        ws.execute("undo_edit")
        self.assertEqual(ws.parameters, {LOAD: {"p_mw": 75}})
        ws.set_parameters(LOAD, {"p_mw": 60})
        self.assertEqual(ws.change_count, 0)

    def test_input_validation_and_source_integrity(self) -> None:
        ws = self.ws
        for uid, fields in [(SLACK, {"p_mw": 0}), (GEN, {"q_mvar": 0}), (GEN, {"vm_pu": 0}),
                            (LOAD, {"q_mvar": np.nan}), (LOAD, {"p_mw": True}), (LINE, {"p_mw": 2})]:
            with self.assertRaises(ValueError):
                ws.set_parameters(uid, fields)
        self.assertEqual(ws.change_count, 0)
        ws.set_service(TX, False)
        with self.assertRaisesRegex(ValueError, "connected"):
            export_raw(ws)
        ws.set_service(TX, True)
        ws.set_service(SLACK, False)
        with self.assertRaisesRegex(ValueError, "Save as"):
            export_raw(ws)
        original = ws.case.source_data
        file = json.loads(save_case(Workspace(load_upload("test.raw", original))))
        file["source"]["file_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "checksum"):
            open_case(json.dumps(file).encode())
        file = json.loads(save_case(ws))
        file["scenario"]["source_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            open_case(json.dumps(file).encode())
        file["scenario"]["source_sha256"] = ws.case.source_sha256
        file["scenario"]["parameters"] = {GEN: {"q_mvar": 2}}
        with self.assertRaisesRegex(ValueError, "Unsupported setpoint"):
            open_case(json.dumps(file).encode())
        record = json.loads(save_scenario(ws))
        record["format"] = "aeglab-switching-v1"
        record.pop("parameters")
        self.assertEqual(open_scenario(ws.case, json.dumps(record).encode()).edits, ws.edits)

    def test_small_initial_view_and_expansion_through_open_bus_switch(self) -> None:
        import pandapower as pp

        case = self.ws.case
        net = case.net.deepcopy()
        pp.create_bus(net, index=404, vn_kv=230)
        idx = pp.create_switch(net, 101, 404, et="b", closed=False)
        buses = _buses(net, net.bus.index.to_numpy())
        study = _complete("switch-fixture", "Synthetic switch", case.source_sha256, net, buses, case.branches, ())
        ws = Workspace(study)
        self.assertEqual(ws.visible, {101, 205, 330, 404})
        ws.execute("focus_bus", bus_id=404)
        ws.execute("grow")
        self.assertEqual(ws.visible, {404, 101})
        self.assertFalse(ws.active(f"switch:{idx}"))

    def test_epc_snapshot_preserves_schedules_and_reproduces_all_bus_and_terminal_results(self) -> None:
        ws = Workspace(load_demo("texas2000_epc"))
        self.assertTrue(supports_epc_export(ws))
        source = gzip.decompress(ws.case.source_data)
        self.assertEqual(export_epc(ws), source)
        ws.set_parameters("load:2:1", {"p_mw": 260., "q_mvar": 72.})
        ws.set_parameters("generator:1502:1", {"p_mw": 162., "vm_pu": 1.041})
        native = export_epc(ws)
        reopened = Workspace(load_upload("working.epc", native))
        self.assertEqual(ws.case.equipment.equipment_id.tolist(), reopened.case.equipment.equipment_id.tolist())
        # Preserve transformer controls, circuit records, continuations and administrative data.
        for section, end in [(b"branch data", b"generator data"), (b"shunt data", b"end")]:
            before = source[source.index(section):source.index(end, source.index(section))]
            after = native[native.index(section):native.index(end, native.index(section))]
            self.assertEqual(before, after)
        for case in (ws, reopened):
            case.execute("run_ac")
            self.assertEqual(case.report["status"], "converged")
        for table, fields in (("buses", ["vm_pu", "angle_degree"]),
                              ("branches", ["p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"])):
            for field in fields:
                np.testing.assert_allclose([b[field] for b in ws.report[table]],
                                           [b[field] for b in reopened.report[table]], rtol=0, atol=1e-7)
        self.assertEqual(ws.editable_values("generator:1502:1"), reopened.editable_values("generator:1502:1"))
        ws.set_service("load:2:1", False)
        with self.assertRaisesRegex(ValueError, "fixed service"):
            export_epc(ws)

    def test_library_reference_preserves_source_identity(self) -> None:
        ws = Workspace(load_demo("ieee14"))
        self.assertFalse(supports_raw_export(ws))
        item = ws.case.equipment[ws.case.equipment.pp_table.eq("load")].iloc[0]
        ws.set_parameters(item.equipment_id, {"p_mw": item.p_mw + 1})
        copy = open_case(save_case(ws))
        self.assertFalse(supports_raw_export(copy))
        self.assertEqual(copy.case.source_sha256, ws.case.source_sha256)
        self.assertEqual(copy.editable_values(item.equipment_id)["p_mw"], item.p_mw + 1)
        with self.assertRaisesRegex(ValueError, "original"):
            export_raw(ws)
