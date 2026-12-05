"""Verify ACTIVS screen error counts, evidence status, and session isolation by scenario."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from GNN import predict_activs

PAGE = Path(__file__).resolve().parents[1] / "pages" / "3_Transmission_screen.py"


class TransmissionScreenTests(unittest.TestCase):
    def test_verified_confusion_rejected_reference_and_stale_invalidation(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"GNN_STUDY_DIR": directory}):
            root = Path(directory) / "ieee"
            root.mkdir()
            app = AppTest.from_file(str(PAGE), default_timeout=30).run()
            self.assertIn("GNN_STUDY_DIR", app.info[0].value)
            case, model = b"test case", b"test model"
            (root / "case_ACTIVSg2000.m").write_bytes(case)
            (root / "activsg2000-prior-voltage.gmodel").write_bytes(model)
            case_hash = sha256(case).hexdigest()
            evidence = root / "replay" / "activsg2000-prior-voltage.json"
            evidence.parent.mkdir()
            comparison = {"checkpoint_sha256": sha256(model).hexdigest(), "splits": {"test": [1, 2]},
                          "split_groups": {"test": [10]}, "models": {"base_context": {
                              "test_validation_cutoff": {"confusion_matrix": [[4, 2], [1, 3]]}}}}
            report = {"case": "activsg2000", "case_sha256": case_hash, "reference_voltage_comparison": comparison}
            evidence.write_text(json.dumps(report))
            mocked = pd.DataFrame({
                "source_bus_id": [101, 102, 103], "nominal_kv": 138., "prior_intact_voltage_pu": 1.,
                "predicted_voltage_violation": [True, True, False], "uncalibrated_violation_score": [.95, .82, .3],
                "verified_voltage_pu": [.93, 1.0, .94], "verified_voltage_violation": [True, False, True],
                "training_group_membership": "unseen_group", "verification_status": "solved_within_study_acceptance",
                "validation_cutoff": .8, "scored_at_utc": "test timestamp",
                "model_sha256": sha256(model).hexdigest(), "source_case_sha256": case_hash})
            original_find_spec = importlib.util.find_spec
            def available(name: str, *args, **kwargs):
                return object() if name == "pandapower" else original_find_spec(name, *args, **kwargs)
            with patch("GNN.activs_source.SOURCE_SHA256", case_hash), patch("importlib.util.find_spec", side_effect=available), \
                    patch.object(predict_activs, "predict", return_value=mocked) as scorer:
                app.run()
                self.assertTrue(any("detected 3 of 4 AC voltage excursions, missed 1 and raised 2 false alerts" in msg.value
                                    for msg in app.caption))
                app.checkbox[0].check().run()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                metrics = {m.label: m.value for m in app.metric}
                self.assertEqual([metrics[k] for k in ("AC violations", "True positives", "False alerts", "Missed violations")],
                                 ["2", "1", "1", "1"])
                app.selectbox[-1].set_value("False alerts").run()
                self.assertEqual(app.dataframe[0].value["Source bus"].tolist(), [102])
                self.assertEqual(scorer.call_count, 1)
                app.number_input[1].set_value(1).run()
                self.assertFalse(app.dataframe)
                scorer.return_value = mocked.drop(columns=["verified_voltage_pu", "verified_voltage_violation"]).assign(
                    verification_status="outside_slack_capability")
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertIn("outside slack capability", app.warning[0].value)
                self.assertNotIn("Missed violations", [m.label for m in app.metric])
                comparison["checkpoint_sha256"] = "different model"
                evidence.write_text(json.dumps(report))
                app.run()
                self.assertFalse(any("detected 3 of 4" in msg.value for msg in app.caption))
                self.assertTrue(any("different case or model" in msg.value for msg in app.warning))


if __name__ == "__main__":
    unittest.main()
