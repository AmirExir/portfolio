"""Verify equipment edits against independent physical inputs and native round trips."""
from __future__ import annotations

import json
import unittest

from GNN.aeg_case import load_demo, load_upload
from GNN.aeg_casefile import export_raw, open_case, save_case
from GNN.aeg_epc_export import export_epc
from GNN.aeg_network_tables import matching_records, network_sheet
from GNN.aeg_parameters import load_q_from_pf
from GNN.aeg_scenario import open_scenario, save_scenario
from GNN.aeg_workspace import Workspace


class PropertyTests(unittest.TestCase):
    def test_working_service_flag_and_source_are_distinct_in_both_inventories(self) -> None:
        ws = Workspace(load_demo("raw3"))
        for uid, group in (("load:330:L1", "load"), ("bus:330", "Buses"), ("line:101:205:A", "Branches")):
            with self.subTest(uid=uid):
                ws.set_service(uid, False)
                working = ws.working_equipment().set_index("equipment_id").loc[uid]
                self.assertFalse(working.in_service)
                self.assertTrue(working.source_in_service)
                sheet = network_sheet(ws, group).set_index("equipment_id").loc[uid]
                self.assertFalse(sheet.working_in_service)
                self.assertTrue(sheet.source_in_service)
                self.assertTrue(ws.case.equipment.set_index("equipment_id").at[uid, "in_service"])
                ws.execute("undo_edit")
                self.assertTrue(ws.working_equipment().set_index("equipment_id").at[uid, "in_service"])

    def test_load_power_factor_roundtrip_undo_and_offline(self) -> None:
        ws = Workspace(load_demo("raw3"))
        uid = "load:330:L1"
        for direction, expected in (("lagging", 45), ("leading", -45)):
            self.assertAlmostEqual(load_q_from_pf(60, .8, direction), expected)
        self.assertEqual(load_q_from_pf(60, 1, "lagging"), 0)
        for args in [(0, .8, "lagging"), (-10, .8, "leading"), (60, 0, "leading"),
                     (60, 1.2, "leading"), (60, float("nan"), "lagging"), (60, .8, "invalid")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                load_q_from_pf(*args)
        ws.execute("run_ac")
        ws.update_properties(uid, name="Foundry", in_service=False,
                             values={"p_mw": 64, "q_mvar": load_q_from_pf(64, .8, "lagging")})
        self.assertIsNone(ws.report)
        self.assertEqual(len(ws.edit_history), 1)
        ws.execute("run_ac")
        self.assertNotIn(uid, ws.report["device_bus_injections"])
        self.assertEqual(ws.report["working_names"], {uid: "Foundry"})
        self.assertEqual(ws.case.net.load.iloc[0].p_mw, 60)
        for copy in (open_case(save_case(ws)), open_scenario(ws.case, save_scenario(ws))):
            self.assertEqual(copy.property_values(uid), ws.property_values(uid))
            copy.set_service(uid, True)
            copy.execute("run_ac")
            self.assertAlmostEqual(copy.report["device_bus_injections"][uid]["q_mvar"], -48)
            self.assertAlmostEqual(copy.report["device_bus_injections"][uid]["p_mw"], -64)
        with self.assertRaisesRegex(ValueError, "aegcase"):
            export_raw(ws)
        ws.execute("undo_edit")
        self.assertEqual(ws.change_count, 0)

    def test_capability_validate_together_and_use_edited_limits(self) -> None:
        ws = Workspace(load_demo("raw3"))
        uid = "generator:205:G2"
        original = ws.property_values(uid)
        ws.execute("run_ac")
        initial_report = ws.report
        with self.assertRaisesRegex(ValueError, "exceeds"):
            ws.update_properties(uid, name="Changed", in_service=False, values={"min_p_mw": 100})
        self.assertIs(ws.report, initial_report)
        self.assertEqual(ws.property_values(uid), original)
        self.assertEqual(len(ws.edit_history), 0)
        ws.update_properties(uid, values={"min_p_mw": 0, "max_p_mw": 20, "max_q_mvar": 1, "min_q_mvar": -1})
        ws.execute("run_ac")
        self.assertEqual(ws.report["status"], "converged")
        inj = ws.report["device_bus_injections"][uid]
        self.assertAlmostEqual(inj["p_mw"], 25)  # Fixed dispatch; MW bounds are assessed.
        self.assertLessEqual(abs(inj["q_mvar"]), 1.00001)  # AC solver enforces PV Q limits.
        self.assertTrue(any(row["equipment_id"] == uid and row["bound"] == "max_p_mw"
                            for row in ws.report["source_limit_violations"]))
        native = Workspace(load_upload("new.raw", export_raw(ws)))
        self.assertEqual(native.property_values(uid), ws.property_values(uid))
        ws.update_properties(uid, values={"max_p_mw": None})
        restored = open_case(save_case(ws))
        self.assertIsNone(restored.property_values(uid)["max_p_mw"])
        restored.execute("run_ac")
        self.assertFalse(any(row["equipment_id"] == uid and row["bound"] == "max_p_mw"
                             for row in restored.report["source_limit_violations"]))
        with self.assertRaisesRegex(ValueError, "unspecified"):
            export_raw(ws)

    def test_display_names_reach_diagram_inventory_report_and_supported_raw_bus(self) -> None:
        ws = Workspace(load_demo("raw3"))
        uid = "bus:330"
        ws.update_properties(uid, name="FOUNDRY")
        self.assertEqual(ws.case.buses[ws.case.buses.equipment_id.eq(uid)].iloc[0]["name"], "VALLEY")
        buses, _ = ws.diagram()
        self.assertEqual(buses.set_index("equipment_id").at[uid, "name"], "FOUNDRY")
        self.assertEqual(matching_records(network_sheet(ws, "Buses"), "Foundry").equipment_id.tolist(), [uid])
        ws.execute("run_ac")
        self.assertEqual(next(b for b in ws.report["buses"] if b["equipment_id"] == uid)["name"], "FOUNDRY")
        self.assertEqual(Workspace(load_upload("new.raw", export_raw(ws))).property_values(uid)["name"], "FOUNDRY")
        ws.update_properties(uid, name="Long native bus name")
        with self.assertRaisesRegex(ValueError, "12 ASCII"):
            export_raw(ws)
        branch = "line:101:205:A"
        ws.update_properties(branch, name="Furnace tie")
        self.assertEqual(matching_records(network_sheet(ws, "Branches"), "furnace").equipment_id.tolist(), [branch])
        self.assertEqual(ws.diagram()[1].set_index("branch_id").at[branch, "name"], "Furnace tie")
        v2 = json.loads(save_scenario(ws))
        v2["format"] = "aeglab-scenario-v2"
        v2.pop("names")
        self.assertEqual(open_scenario(ws.case, json.dumps(v2).encode()).names, {})

    def test_branch_shunt_and_transformer_inputs(self) -> None:
        ws = Workspace(load_demo("raw3"))
        transformer = "transformer:205:330:T1"
        self.assertAlmostEqual(ws.property_values(transformer)["series_x_pu"], .07)
        ws.update_properties(transformer, values={"series_x_pu": .09, "series_r_pu": .01})
        reopened = Workspace(load_upload("working.raw", export_raw(ws)))
        self.assertAlmostEqual(reopened.property_values(transformer)["series_x_pu"], .09)
        self.assertAlmostEqual(reopened.property_values(transformer)["series_r_pu"], .01)
        for case in (ws, reopened):
            case.execute("run_ac")
        self.assertAlmostEqual(reopened.report["buses"][-1]["vm_pu"], ws.report["buses"][-1]["vm_pu"], places=10)
        shunt = "shunt:330:C1"
        ws.update_properties(shunt, values={"q_mvar": -8})
        reopened = Workspace(load_upload("worked.raw", export_raw(ws)))
        self.assertEqual(reopened.property_values(shunt)["q_mvar"], -8)
        ws.execute("run_ac")
        uid = "line:101:205:A"
        first = next(r["p_from_mw"] for r in ws.report["branches"] if r["equipment_id"] == uid)
        with self.assertRaisesRegex(ValueError, "positive"):
            ws.update_properties(uid, values={"length_km": 0})
        ws.update_properties(uid, values={"x_ohm_per_km": 104.5})
        ws.execute("run_ac")
        self.assertNotAlmostEqual(first, next(r["p_from_mw"] for r in ws.report["branches"] if r["equipment_id"] == uid))
        with self.assertRaisesRegex(ValueError, "aegcase"):
            export_raw(ws)
        ws = Workspace(load_demo("cigre_mv"))
        with self.assertRaisesRegex(ValueError, "impedance"):
            ws.update_properties("trafo:0", values={"vk_percent": 1, "vkr_percent": 2})
        ws.update_properties("trafo:0", values={"vk_percent": 10, "vkr_percent": 1})
        ws.execute("run_ac")
        self.assertEqual(ws.report["status"], "converged")
        self.assertIsNone(ws.property_values("ext_grid:0")["max_p_mw"])
        ws.update_properties("ext_grid:0", values={"max_p_mw": 2})
        ws.execute("run_ac")
        self.assertTrue(any(row["bound"] == "max_p_mw" for row in ws.report["source_limit_violations"]))

    def test_epc_limits_reopen_with_same_unit_id(self) -> None:
        ws = Workspace(load_demo("texas2000_epc"))
        uid = "generator:1502:1"
        original = ws.property_values(uid)
        ws.update_properties(uid, values={"max_p_mw": original["max_p_mw"] + 10,
                                          "max_q_mvar": original["max_q_mvar"] + 5})
        other = Workspace(load_upload("worked.epc", export_epc(ws)))
        self.assertEqual(other.property_values(uid), ws.property_values(uid))
        ws.update_properties(uid, name="East unit")
        with self.assertRaisesRegex(ValueError, "aegcase"):
            export_epc(ws)
