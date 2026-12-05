"""Check editable identifiers, operating states, format boundaries and independent AC results."""
from __future__ import annotations

import gzip
import hashlib
import unittest

import numpy as np
import pandapower as pp

from GNN.aeg_case import load_demo, load_upload
from GNN.aeg_matpower import read_matpower
from GNN.pslf_case import DEMO_EPC
from GNN.tests.test_raw_interchange import tiny_raw


CASE_M = b"""function mpc = tiny
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
 10 3 0  0 0 0 1 1 0 115 1 1.1 0.9;
 55 1 20 4 0 0 1 1 0 115 1 1.1 0.9;
 91 1 0  0 0 0 1 1 0 13.8 1 1.1 0.9
];
mpc.gen = [10 20 4 100 -100 1 100 1 100 0];
mpc.branch = [10 55 .02 .12 0 30 36 0 0 0 1 -360 360;
              10 55 .02 .12 0 30 36 0 0 0 0 -360 360;
              55 91 0 .03 0 0 0 0 1.025 0 0 -360 360];
mpc.bus_name = {'A'; 'B 100%'; 'C''s transformer'};
end
"""


class EditableCaseTests(unittest.TestCase):
    def test_literal_input_preserves_source_identity_status_and_missing_ratings(self) -> None:
        case = load_upload("test.m", CASE_M)
        self.assertEqual(case.source_sha256, hashlib.sha256(CASE_M).hexdigest())
        self.assertEqual(case.buses.name.tolist(), ["A", "B 100%", "C's transformer"])
        self.assertEqual(case.branches.branch_id.to_list(), ["branch:1", "branch:2", "branch:3"])
        self.assertEqual(case.branches.emergency_rating_mva.dropna().tolist(), [36, 36])
        self.assertTrue(np.isnan(case.branches.rating_mva.iloc[2]))
        self.assertEqual(case.net.trafo.in_service.to_list(), [False])
        self.assertEqual(case.net.line.in_service.to_list(), [True, False])
        self.assertEqual(case.buses.lon.isna().sum(), 3)
        self.assertIn("generator:1", set(case.equipment.equipment_id))
        pp.runpp(case.net, numba=False)
        # Independent exact receiving-end voltage root for a radial series impedance and PQ demand.
        s, z = .20 + .04j, .02 + .12j
        zs = z * s.conjugate()
        expected = np.sqrt((1 - 2 * zs.real + np.sqrt((1 - 2 * zs.real)**2 - 4 * abs(zs)**2)) / 2)
        self.assertAlmostEqual(case.net.res_bus.at[55, "vm_pu"], expected, places=8)

    def test_syntax_and_uninterpreted_controls_reject_before_conversion(self) -> None:
        for data in (CASE_M.replace(b"mpc.baseMVA = 100", b"mpc.baseMVA = 50+50"),
                     CASE_M.replace(b"mpc.bus = [", b"misleading_code();\nmpc.bus = ["),
                     CASE_M.replace(b"mpc.gen = [", b"mpc.dcline = [1 2];\nmpc.gen = ["),
                     CASE_M.replace(b"10 55 .02", b"44 55 .02"), CASE_M.replace(b"1 100 1 100 0", b"1 100 0 100 0"),
                     CASE_M.replace(b"91 1 0", b"55 1 0"), CASE_M.replace(b"0 30 36", b"0 -30 36"),
                     CASE_M.replace(b"0 1.025 0 0", b"0 1.025 NaN 0"),
                     CASE_M.replace(b"55 91 0 .03", b"91 55 0 .03")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                read_matpower(data)
        with self.assertRaisesRegex(ValueError, "Other formats"):
            load_upload("unsafe.pkl", b"data")
        with self.assertRaisesRegex(ValueError, "8 MiB"):
            load_upload("too-big.raw.gz", gzip.compress(b"x" * (8 * 1024**2 + 1)))

    def test_ieee_native_numbers_and_unqualified_limits(self) -> None:
        case = load_demo("ieee14")
        self.assertEqual(case.buses.iloc[0][["bus_id", "pp_index"]].tolist(), [1, 0])
        self.assertEqual(case.branches.iloc[0][["from_bus", "to_bus"]].tolist(), [1, 2])
        self.assertTrue(case.branches.rating_mva.isna().all())
        self.assertEqual(len(set(case.equipment.equipment_id)), len(case.equipment))
        rts = load_demo("ieee24")
        np.testing.assert_allclose(sorted(set(rts.branches.rating_mva.round())), [175, 400, 500])

    def test_terminal_switch_is_separate_from_branch_service_flag(self) -> None:
        case = load_demo("cigre_mv")
        switches = case.equipment.query("pp_table == 'switch' and not in_service")
        self.assertGreater(len(switches), 0)
        key = switches.branch_id.iloc[0]
        self.assertFalse(case.branches.set_index("branch_id").at[key, "in_service"])
        self.assertTrue(case.equipment.set_index("equipment_id").at[key, "in_service"])

    def test_raw_preserves_device_circuit_and_offline_load_identity(self) -> None:
        raw = tiny_raw().replace(b"2,'1',1,1,1,10,2,0,0,0,0,1", b"2,'1',1,1,1,10,2,0,0,0,0,1\n2,'B',0,1,1,100,20,0,0,0,0,1")
        case = load_upload("two.raw", raw)
        inv = case.equipment.set_index("equipment_id")
        self.assertFalse(inv.at["load:2:B", "in_service"])
        self.assertTrue(inv.at["load:2:1", "in_service"])
        self.assertAlmostEqual(inv.at["load:2:B", "p_mw"], 100)
        self.assertEqual(inv.at["line:1:2:1", "emergency_rating_mva"], 40)
        self.assertEqual(inv.at["generator:1:1", "bus_id"], 1)
        self.assertEqual(case.buses.name.tolist(), ["Bus / A", "B"])
        with self.assertRaisesRegex(ValueError, "source|ambiguous"):
            load_upload("dup.raw", raw.replace(b"2,'B'", b"2,'1'"))

    def test_epc_preserves_source_devices_and_recovers_saved_state(self) -> None:
        case = load_demo("texas2000_epc")
        self.assertEqual((len(case.buses), len(case.branches)), (2007, 3043))
        self.assertEqual(len(case.net.load), 1417)
        equipment = case.equipment.set_index("equipment_id")
        self.assertIn("generator:1:1", equipment.index)
        self.assertIn("svd:58:1", equipment.index)
        self.assertEqual(int(equipment.at["line:2:4:1", "from_bus"]), 2)
        self.assertTrue(case.branches.emergency_rating_mva.isna().all())
        self.assertTrue(case.net.converged)
        self.assertIn("saved-state differences", " ".join(case.notes))
        # Mismatch at an unregulated bus must prevent the edited input from opening.
        invalid = gzip.decompress(DEMO_EPC.read_bytes())
        import re
        match = re.search(rb'(?m)^\s*2 "Dallas 115[^\n]+: +1 +\d+\.\d+ +(\d+\.\d+)', invalid)
        self.assertIsNotNone(match)
        invalid = invalid[:match.start(1)] + b"1.400000" + invalid[match.end(1):]
        with self.assertRaisesRegex(ValueError, "saved-state comparison|differs from the EPC source"):
            load_upload("changed.epc", invalid)

    def test_aux_editable_projection_keeps_offline_devices_and_archive_parity(self) -> None:
        case = load_demo("activsg2000_aux")
        inv = case.equipment
        units = inv[inv.pp_table.isin(["ext_grid", "gen", "sgen"])]
        shunts = inv[inv.pp_table.eq("shunt")]
        self.assertEqual((len(units), int((~units.in_service).sum())), (544, 112))
        self.assertEqual((len(shunts), int((~shunts.in_service).sum())), (157, 5))
        self.assertEqual((len(case.net.load), len(case.branches)), (1350, 3206))
        self.assertTrue(case.net.converged)
        self.assertTrue(case.buses[["lon", "lat"]].notna().all().all())
        self.assertIn("generator:7098:1", units.equipment_id.tolist())
        self.assertIn("Base-case differences", " ".join(case.notes))
        with self.assertRaisesRegex(ValueError, "Case workbench"):
            load_upload("other.aux", b"unqualified AUX")


if __name__ == "__main__":
    unittest.main()
