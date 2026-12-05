"""Validate source identities and independent terminal references for the PSLF snapshot route."""
import gzip
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from GNN.pslf_case import DEMO_EPC, DEMO_SHA256, compare_demo_terminals, inspect_epc


@unittest.skipUnless(importlib.util.find_spec("powerio") and importlib.util.find_spec("pandapower"),
                     "requires PowerIO and pandapower")
class PSLFCaseTests(unittest.TestCase):
    def test_public_ac_snapshot_matches_source_and_preserves_parallel_circuits(self) -> None:
        report = inspect_epc(DEMO_EPC, replay=True)
        self.assertEqual(report["source_sha256"], DEMO_SHA256)
        self.assertEqual(report["summary"], {"bus_count": 2007, "branch_count": 3043, "line_count": 2481,
                                             "transformer_count": 562, "generator_count": 282, "load_count": 1417,
                                             "shunt_count": 41, "base_mva": 100.0})
        self.assertEqual(len(report["devices"]), 1740)
        replay = report["replay"]
        self.assertEqual(replay["status"], "source_bus_state_matched")
        self.assertLess(replay["max_vm_error_pu"], 0.00001)
        self.assertLess(replay["max_angle_error_deg"], 0.001)
        # Original MW/Mvar independently stored in the source author's paired MATPOWER file.
        branch = report["branches"][0]
        self.assertEqual((branch["from_bus"], branch["to_bus"], branch["circuit_id"]), (2, 4, "1"))
        for key, expected in (("replay_from_mw", -85.98), ("replay_from_mvar", -31.95),
                              ("replay_to_mw", 86.16), ("replay_to_mvar", 21.87)):
            self.assertAlmostEqual(branch[key], expected, delta=0.05)
        self.assertAlmostEqual(branch["replay_loading_percent"], 100 * branch["replay_max_terminal_mva"] / 207.4)
        self.assertTrue(any(b["circuit_id"] == "2" for b in report["branches"]))
        self.assertTrue(any("svd data" in d for d in report["diagnostics"]))
        self.assertEqual(report["replay_limitations"], [])
        companion = DEMO_EPC.parents[1] / "powerworld" / "Texas2000_June2016.m.gz"
        check = compare_demo_terminals(report, companion)
        self.assertEqual(check["circuits_compared"], 3043)
        self.assertTrue(check["matched"])
        self.assertLess(max(check["maximum_absolute_error"].values()), 0.034)
        with self.assertRaisesRegex(ValueError, "same-release"):
            compare_demo_terminals(report, DEMO_EPC)

    def test_source_state_mismatch_is_visible(self) -> None:
        original = gzip.decompress(DEMO_EPC.read_bytes())
        old = b"0.981038 0.981038 -16.83769"
        self.assertEqual(original.count(old), 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.epc"
            path.write_bytes(original.replace(old, b"0.981038 0.950000 -16.83769"))
            report = inspect_epc(path, replay=True)
        self.assertEqual(report["replay"]["status"], "source_bus_state_mismatch")
        self.assertGreater(report["replay"]["max_vm_error_pu"], 0.03)

    def test_unsupported_zip_load_blocks_calculated_results(self) -> None:
        original = gzip.decompress(DEMO_EPC.read_bytes())
        old = b"249.850488 71.207392 0.000000"
        self.assertEqual(original.count(old), 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "zip.epc"
            path.write_bytes(original.replace(old, b"249.850488 71.207392 1.000000"))
            report = inspect_epc(path, replay=True)
        self.assertEqual(report["replay"]["status"], "unsupported_for_replay")
        self.assertTrue(any("Voltage-dependent" in p for p in report["replay_limitations"]))
        self.assertNotIn("replay_voltage_pu", report["buses"][0])

    def test_wrong_section_count_and_non_case_input_fail(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "incomplete.epc"
            path.write_bytes(b'bus data [2]\n 1 "One" 115.0 : 0 1.0 1.0 0.0\nend\n')
            with self.assertRaisesRegex(ValueError, "bus count differs"):
                inspect_epc(path)
            with self.assertRaisesRegex(ValueError, "full PSLF"):
                inspect_epc(path.with_suffix(".dyd"))


if __name__ == "__main__":
    unittest.main()
