"""Exercise the actual native-file and AC case paths on the public synthetic sources."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from GNN.powerworld_case import DEMO_AUX, solve_powerworld_aux, solve_public_pwb
from GNN.powerworld_io import DEMO_PWB, _export_with_simauto, export_pwb_raw, inspect_powerworld


@unittest.skipUnless(find_spec("pandapower"), "Public AC replay requires pandapower.")
class AuxiliaryReplayTest(unittest.TestCase):
    def test_independent_ac_and_preserved_equipment(self) -> None:
        report = solve_powerworld_aux()
        summary = report["summary"]
        self.assertEqual((summary["bus_count"], summary["branch_count"], summary["generator_count"],
                          summary["online_generator_count"]), (2000, 3206, 544, 432))
        self.assertEqual(summary["reactive_limited_generator_buses"], 164)
        self.assertLess(summary["max_voltage_difference_pu"], 1e-5)
        self.assertLess(summary["max_terminal_q_difference_mvar"], 0.03)
        self.assertEqual(summary["over_rate_a_count"], 0)
        self.assertEqual(len({(u["bus_id"], u["unit_id"]) for u in report["generators"]}), 544)
        branches = report["branches"]
        self.assertEqual(len({(b["from_bus"], b["to_bus"], b["circuit_id"]) for b in branches}), 3206)
        self.assertEqual(sum(b["kind"] == "Transformer" for b in branches), 861)
        for b in branches[::300]:
            peak = max(np.hypot(b["p_from_mw"], b["q_from_mvar"]), np.hypot(b["p_to_mw"], b["q_to_mvar"]))
            self.assertAlmostEqual(b["loading_percent"], 100 * peak / b["rating_a_mva"])
        self.assertEqual({r["circuit_id"] for r in branches if {r["from_bus"], r["to_bus"]} == {5346, 5441}}, {"1", "2"})

    def test_rejects_nonqualified_aux(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.aux"
            path.write_bytes(b"DATA (Bus, [BusNum])\n{\n  1\n}")
            with self.assertRaisesRegex(ValueError, "exact February 2018"):
                solve_powerworld_aux(path)


@unittest.skipUnless(find_spec("powerio"), "Native binary reader requires powerio==0.12.5.")
class PowerWorldInventoryTest(unittest.TestCase):
    def test_native_binary_inventory_and_reference_warning(self) -> None:
        report = inspect_powerworld()
        summary = report["summary"]
        self.assertEqual((summary["bus_count"], summary["branch_count"], summary["generator_count"],
                          summary["load_count"], summary["shunt_count"]), (2007, 3043, 282, 1417, 41))
        self.assertAlmostEqual(summary["source_load_mw"], 49775.555014, places=4)
        self.assertEqual(summary["reference_bus_count"], 0)
        self.assertIn("NO_DECODED_REFERENCE_BUS", {d["code"] for d in report["diagnostics"]})
        self.assertNotIn("voltage_pu", report["buses"][0])
        self.assertNotIn("p_from_mw", report["branches"][0])
        self.assertEqual(len({b["reader_uid"] for b in report["branches"]}), 3043)

    def test_aux_inventory_exposes_diagnostics(self) -> None:
        report = inspect_powerworld(DEMO_AUX)
        self.assertEqual(report["summary"]["bus_count"], 2000)
        self.assertEqual(report["summary"]["branch_count"], 3206)
        self.assertIn("READ.POWERWORLD.RETAINED_SOURCE_ONLY", {d["code"] for d in report["diagnostics"]})
        with self.assertRaisesRegex(ValueError, "PWD is a drawing"):
            inspect_powerworld(DEMO_PWB.with_suffix(".pwd"))

    @unittest.skipUnless(find_spec("pandapower"), "Public AC replay requires pandapower.")
    def test_pwb_uses_paired_reference_and_independent_terminal_table(self) -> None:
        report = solve_public_pwb()
        summary = report["summary"]
        self.assertEqual(summary["reference_bus_id"], 1)
        self.assertEqual(summary["reactive_limited_generator_buses"], 65)
        self.assertLess(summary["max_voltage_difference_pu"], 1e-7)
        self.assertLess(summary["max_angle_difference_deg"], 1e-5)
        self.assertLess(summary["max_terminal_p_difference_mw"], 0.0051)
        self.assertLess(summary["max_terminal_q_difference_mvar"], 0.0051)
        self.assertEqual(report["buses"][0]["companion_name"], "Glen Rose 2 G0")
        self.assertEqual(len(report["branches"]), 3043)
        self.assertTrue(all(np.isfinite(b["loading_percent"]) for b in report["branches"]))
        with self.assertRaisesRegex(ValueError, "exact June 2016"):
            solve_public_pwb(DEMO_AUX)


class SimAutoBoundaryTest(unittest.TestCase):
    def test_checked_export_uses_a_copy_and_handles_vendor_failure(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.pwb"
            source.write_bytes(b"test double")
            output = Path(directory) / "study.raw"
            sim = Mock()
            def open_copy(path: str) -> tuple[str]:
                self.assertNotEqual(Path(path), source)
                self.assertEqual(Path(path).read_bytes(), source.read_bytes())
                return ("",)
            def save(path: str, revision: str, overwrite: bool) -> tuple[str]:
                self.assertEqual(revision, "PTI33")
                self.assertIs(overwrite, False)
                Path(path).write_bytes(b"0,100.0,33,0,0,60 / test fixture\n")
                return ("",)
            sim.OpenCase.side_effect = open_copy
            sim.SaveCase.side_effect = save
            sim.CloseCase.return_value = ("",)
            _export_with_simauto(source, output, sim)
            self.assertTrue(output.is_file())
            self.assertEqual(source.read_bytes(), b"test double")
            with self.assertRaises(FileExistsError):
                export_pwb_raw(source, output)
            sim.SaveCase.side_effect = None
            sim.SaveCase.return_value = ("license denied",)
            failed = Path(directory) / "failed.raw"
            with self.assertRaisesRegex(RuntimeError, "SaveCase.*license denied"):
                _export_with_simauto(source, failed, sim)
            self.assertFalse(failed.exists())
            self.assertEqual(sim.CloseCase.call_count, 2)
