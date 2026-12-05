"""Check source branch alignment and model-specific errors on the thermal screening page."""
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from GNN import predict_activs_thermal

PAGE = Path(__file__).resolve().parents[1] / "pages" / "4_Transmission_thermal.py"


class ThermalPageTests(unittest.TestCase):
    def test_each_method_reports_its_own_false_alerts_only_after_accepted_ac(self) -> None:
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"GNN_STUDY_DIR": temp}):
            case_dir = Path(temp) / "ieee"
            model_dir = case_dir / "thermal"
            model_dir.mkdir(parents=True)
            (case_dir / "case_ACTIVSg2000.m").write_bytes(b"case")
            (model_dir / "activsg2000-thermal.gmodel").write_bytes(b"model")
            case_hash, model_hash = [sha256(text).hexdigest() for text in (b"case", b"model")]
            rows = pd.DataFrame({
                "matpower_branch_row_1based": [4, 2, 9], "source_from_bus": [10, 53, 99], "source_to_bus": [9, 7, 2],
                "source_rate_a_mva": 51., "dc_estimated_loading_percent": [97., 100., 110.],
                "dc_physical_alarm": [False, False, True], "dc_validation_alarm": [False, True, True],
                "uncalibrated_gnn_violation_score": [.99, .55, .01], "gnn_alarm": [True, True, False],
                "verified_ac_loading_percent": [100., 98., 103.], "verified_ac_thermal_violation": [False, False, True],
                "verification_status": "accepted", "scheduled_total_demand_mw": 14000.,
                "gnn_validation_cutoff": .5, "dc_validation_cutoff_percent": 99.,
                "model_group_membership": "unseen_group", "source_case_sha256": case_hash, "model_sha256": model_hash})
            def available(name: str, *args, **kwargs):
                return object() if name == "pandapower" else find_spec(name, *args, **kwargs)
            with patch("GNN.activs_source.SOURCE_SHA256", case_hash), patch("importlib.util.find_spec", side_effect=available), \
                    patch.object(predict_activs_thermal, "predict", return_value=rows) as scorer:
                app = AppTest.from_file(str(PAGE), default_timeout=30).run()
                app.checkbox[0].check().run()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertIn("1 of 3 branches", app.success[0].value)
                self.assertEqual(app.dataframe[0].value["False alerts"].tolist(), [2, 1, 0])
                self.assertEqual(app.dataframe[0].value["Missed overloads"].tolist(), [1, 0, 0])
                app.selectbox[0].set_value("GNN, validation cutoff · false alerts").run()
                alerts = app.dataframe[1].value
                self.assertEqual(alerts["MATPOWER branch row (1-based)"].tolist(), [4, 2])
                self.assertEqual(alerts["DC loading (% rate A)"].tolist(), [97., 100.])
                self.assertEqual(scorer.call_count, 1)
                app.number_input[1].set_value(2).run()
                self.assertFalse(app.dataframe)
                scorer.return_value = rows.assign(verification_status="ac_nonconverged")
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertIn("ac nonconverged", app.warning[0].value)
                self.assertNotIn("False alerts", app.dataframe[0].value.columns)
                self.assertNotIn("AC overload", app.dataframe[1].value.columns)
