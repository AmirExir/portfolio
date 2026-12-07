"""Verify the shareable public evidence without requiring ML or simulator dependencies."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from GNN.export_public_results import PROJECT, SNAPSHOT_PATH, _matrix_row, _residual, build_snapshot


class PublicResultsTests(unittest.TestCase):
    def test_standalone_snapshot_retains_denominators_and_provenance(self) -> None:
        snapshot = json.loads(SNAPSHOT_PATH.read_text())
        self.assertEqual(snapshot["schema_version"], 1)
        studies = {s["id"]: s for s in snapshot["studies"]}
        self.assertEqual(set(studies), {"balanced_feeder", "annual_feeder", "tx_voltage", "tx_thermal", "tx_residual",
                                      "phase_voltage", "stability"})
        for study in studies.values():
            self.assertRegex(study["report_sha256"], "^[a-f0-9]{64}$")
            for digest in study["source_hashes"].values():
                self.assertRegex(digest, "^[a-f0-9]{64}$")
            denominators = {}
            for row in study["rows"]:
                self.assertEqual(row["tp"] + row["fn"], row["actual"])
                self.assertEqual(row["tp"] + row["fp"] + row["tn"] + row["fn"], row["observations"])
                counts = row["actual"], row["observations"]
                self.assertEqual(denominators.setdefault(row["target"], counts), counts)
                flagged = row["tp"] + row["fp"]
                self.assertEqual(row["precision"], row["tp"] / flagged if flagged else None)
        thermal = {r["method_id"]: r for r in studies["tx_thermal"]["rows"]}
        self.assertEqual(thermal["dc_validation"]["fp"], 2)
        self.assertEqual(thermal["gnn"]["actual"], 12)
        self.assertIsNone(thermal["branch_majority"]["precision"])
        residual = studies["tx_residual"]
        self.assertEqual(residual, _residual(PROJECT / "demo/ieee/thermal", studies["tx_thermal"]))
        self.assertEqual(residual["coverage"], studies["tx_thermal"]["coverage"])
        rows = {r["method_id"]: r for r in residual["rows"]}
        self.assertEqual(rows["previous_classifier"]["fp"], thermal["gnn"]["fp"])
        self.assertNotIn("mae", rows["previous_classifier"])
        for method in ("residual", "dc", "ridge"):
            fixed, review = (rows[f"{method}_{cut}"] for cut in ("physical", "validation"))
            self.assertGreaterEqual(fixed["mae"], 0)
            self.assertEqual(fixed["mae_unit"], "percentage points")
            self.assertEqual(fixed["mae"], review["mae"])
            self.assertEqual((fixed["actual"], fixed["observations"]), (12, 234038))
        self.assertEqual(studies["stability"]["rows"], [])
        self.assertEqual(studies["stability"]["measurements"]["monitored_buses"], 6)

    def test_months_reconcile_and_missing_hours_are_visible(self) -> None:
        annual = next(s for s in json.loads(SNAPSHOT_PATH.read_text())["studies"] if s["id"] == "annual_feeder")
        self.assertEqual(annual["coverage"]["calendar_hours"] - annual["coverage"]["attempted"], 25)
        for yearly in (r for r in annual["rows"] if r["method_id"] == "gnn_point"):
            months = [r for r in annual["monthly"] if r["target"] == yearly["target"]]
            self.assertEqual(len({r["month"] for r in months}), 12)
            self.assertEqual(sum(r["hours"] for r in months), annual["coverage"]["accepted"])
            for key in ("tp", "fp", "fn", "observations"):
                self.assertEqual(sum(r[key] for r in months), yearly[key])

    def test_inconsistent_confusion_counts_are_rejected(self) -> None:
        metrics = {"confusion_matrix": [[8, 2], [1, 4]]}
        with self.assertRaises(ValueError):
            _matrix_row("Thermal", "model", "Test", metrics, 14, 5)
        with self.assertRaises(ValueError):
            _matrix_row("Thermal", "model", "Test", metrics, 15, 6)
        with self.assertRaises(ValueError):
            _matrix_row("Thermal", "model", "Test", {"confusion_matrix": [[8, -1], [1, 4]]}, 12, 5)

    def test_missing_sources_preserve_existing_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "prior.json"
            destination.write_text('{"preserved":true}')
            cmd = [sys.executable, "-m", "GNN.export_public_results", "--reference", str(Path(tmp) / "missing"),
                   "--output", str(destination)]
            result = subprocess.run(cmd, cwd=PROJECT.parent, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Could not export public evidence", result.stderr)
            self.assertEqual(destination.read_text(), '{"preserved":true}')

    def test_full_reports_reproduce_snapshot_when_available(self) -> None:
        reference = PROJECT / "runs/reference"
        inputs = ("ieee/replay/activsg2000-prior-voltage.json", "ieee/thermal/activsg2000-thermal-evaluation.json",
                  "feeder/mv_oberrhein-study.json", "feeder/scores.json", "feeder/chronological-2019.json",
                  "phase/ieee13.json", "dynamics/gnn-kundur-dynamics-refined.json")
        if not all((reference / name).is_file() for name in inputs):
            self.skipTest("Full public benchmark run bundle is optional")
        self.assertEqual(json.loads(SNAPSHOT_PATH.read_text()), build_snapshot(reference))
