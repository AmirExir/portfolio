"""Exercise locally stored studies through the results page on a fresh checkout."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from GNN.study_results import chronological_table, intact_thermal_table

PAGE = Path(__file__).resolve().parents[1] / "pages" / "2_Study_results.py"


class StudyPageTests(unittest.TestCase):
    def test_sparse_heat_and_hourly_review_counts(self) -> None:
        metrics = {"confusion_matrix": [[8, 1], [2, 3]], "average_precision": .7,
                   "positive_groups_with_at_least_one_correct_branch": 1}
        thermal = {"split_support": {"test": {"branch_observations": 14}}, "test": {key: metrics for key in
                   ("gnn_validation_cutoff", "gnn_argmax", "dc_physical_cutoff", "dc_validation_cutoff",
                    "training_branch_majority", "training_branch_frequency_validation_cutoff")}}
        self.assertEqual(intact_thermal_table(thermal)["Actual positives"].tolist(), [5] * 6)
        thermal["split_support"]["test"]["branch_observations"] -= 1
        with self.assertRaisesRegex(ValueError, "test support"):
            intact_thermal_table(thermal)
        counts = {"tp": 3, "fp": 1, "fn": 2, "precision": .75, "recall": .6}
        block = {"entities": 14, "positive_entities": 5, "screens": {"gnn_point": {**counts, "mae": .02},
                 "radial": {**counts, "mae": .04}, "gnn_review_band": counts}}
        hourly = {"results": {"voltage": {"all": block}}, "error_units": {"voltage": "pu"}}
        rows = chronological_table(hourly, "voltage", "all")
        self.assertEqual(rows["False negatives"].tolist(), [2, 2, 2])
        self.assertTrue(rows["MAE (pu)"].isna().iloc[2])
        block["positive_entities"] = 6
        with self.assertRaisesRegex(ValueError, "AC observations"):
            chronological_table(hourly, "voltage", "all")

    def test_attempts_binary_counts_trace_hash_and_missing_results(self) -> None:
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"GNN_STUDY_DIR": temp}):
            root = Path(temp)
            app = AppTest.from_file(str(PAGE)).run()
            self.assertFalse(app.exception)
            self.assertIn("GNN_STUDY_DIR", app.info[0].value)
            (root / "ieee").mkdir()
            # Deliberately use a new case name to exercise case-independent discovery.
            study = {"case": "fixture-2000", "case_sha256": "a" * 64, "inventory": {"bus": 2000},
                     "seed": 1, "executed_at": "fixture", "sampling": "fixture", "topology": "fixture",
                     "study_limits": "fixture", "scope": {}, "scenarios": [{"status": "solved"}, {"status": "nonconverged"}],
                     "evaluations": {"voltage": {"test": {"confusion_matrix": [[30, 3], [2, 5]]},
                                                  "settings": {"model": "residual"}, "split_groups": {"test": ["a"]}},
                                     "thermal": {"status": "insufficient eligible groups", "eligible_groups": 1}}}
            (root / "ieee" / "future-case.json").write_text(json.dumps(study))
            app.run()
            self.assertFalse(app.error)
            self.assertEqual([m.value for m in app.metric], ["1", "2", "1"])
            self.assertEqual(app.dataframe[0].value.iloc[0]["Reason"], "nonconverged")
            counts = app.dataframe[1].value.iloc[0]
            self.assertEqual([counts[k] for k in ("True positives", "False positives", "False negatives",
                                                  "Actual positives", "Test entities")], [5, 3, 2, 7, 40])
            self.assertIn("insufficient eligible groups", app.info[0].value)
            study["evaluations"] = {}
            model = {"validation_cutoff": 0.8, "test_validation_cutoff": {"confusion_matrix": [[8, 1], [2, 3]]}}
            study["reference_voltage_comparison"] = {
                "selection": "Selected on validation groups", "split_groups": {"test": ["a"]},
                "models": {"original": model, "base_context": model},
                "unchanged_base_voltage": {"confusion_matrix": [[9, 0], [5, 0]]}}
            (root / "ieee" / "future-case.json").write_text(json.dumps(study))
            app.run()
            self.assertFalse(app.error)
            comparison = app.dataframe[1].value
            self.assertEqual(comparison["True positives"].tolist(), [3, 3, 0])
            self.assertEqual(comparison["Model"].tolist(), ["Original features", "Base-context features", "Unchanged base voltage"])
            (root / "phase").mkdir()
            score = {"all": {"mae_pu": .002, "true_positives": 8, "false_positives": 2, "false_negatives": 1,
                             "low": 3, "high": 6, "observations": 20}}
            phase = {"executed_at": "fixture", "training": {"splits": {"test": ["a"]}},
                     "study": {"inventory": {"compiled_bus_names": 16, "phase_nodes": 41},
                               "converged_scenarios": 10, "voltage_units": "pu", "criteria": "experiment only",
                               "solver_mode": "fixture", "sampling": "fixture", "source_revision": "fixture", "source_sha256": {}},
                     "test": {key: score for key in ("phase_gnn", "ridge", "nominal_snapshot")}}
            (root / "phase" / "ieee13.json").write_text(json.dumps(phase))
            app.radio[0].set_value("Unbalanced feeder").run()
            self.assertFalse(app.error)
            self.assertFalse(app.exception)
            phase_scores = app.dataframe[0].value
            self.assertEqual(phase_scores["Model"].tolist(), ["Phase GNN", "Ridge regression", "Nominal snapshot"])
            self.assertEqual(phase_scores["False negatives"].tolist(), [1, 1, 1])
            (root / "dynamics").mkdir()
            csv = root / "dynamics" / "study.csv"
            csv.write_text("time_s,bus_1_vm_pu\n0,1.0\n12,1.0\n")
            dynamic = {"case": "fixture-dynamics", "case_sha256": "b" * 64, "executed_at_utc": "fixture",
                       "event": {"type": "fixture", "applied_s": 1.0, "cleared_s": 1.1},
                       "simulation": {"converged": True, "run_horizon_s": 12, "requested_step_s": 1 / 120,
                                      "number_of_samples": 2}, "eligible_buses": 1, "all_buses": 2, "threshold_pu": .90,
                       "recovery": [{"bus": "1", "nominal_kv": 230, "min_post_clear_pu": .97,
                                     "first_return_after_clear_s": .001, "stays_above_through_trace_after_clear_s": .001}],
                       "modal_scope": "initial equilibrium", "modes": [{"damped_hz": .65, "damping_percent": 3.4}],
                       "trace_csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(), "criteria_reference": {}}
            (root / "dynamics" / "study.json").write_text(json.dumps(dynamic))
            app.radio[0].set_value("Dynamic stability").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("plotly_chart")), 1)
            self.assertEqual(app.dataframe[1].value.iloc[0]["Damping (%)"], 3.4)
            csv.write_text("corrupt")
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("SHA-256", app.error[0].value)
            self.assertFalse(app.get("plotly_chart"))


if __name__ == "__main__":
    unittest.main()
