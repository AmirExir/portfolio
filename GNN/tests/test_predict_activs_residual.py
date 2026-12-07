"""Check the units, verification gate and source alignment of the residual transmission screen."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from GNN import activs_source, predict_activs_residual as screen
from GNN.network_plot import screen_values


class ResidualScreenTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "ieee" / "case_ACTIVSg2000.m"
        thermal = self.source.parent / "thermal"
        thermal.mkdir(parents=True)
        self.source.write_bytes(b"fixture")
        self.checkpoint = thermal / "activsg2000-thermal-residual.gmodel"
        self.checkpoint.write_bytes(b"weights")
        (thermal / "activsg2000-thermal.gmodel").write_bytes(b"classifier")
        self.digest = sha256(self.source.read_bytes()).hexdigest()
        self.study = Mock()
        self.study.branches.return_value = pd.DataFrame({
            "matpower_branch_row_1based": [9, 2], "source_from_bus": [10, 11], "source_to_bus": [11, 12],
            "source_rate_a_mva": [10., 8.],
        })
        self.prior = np.array([[6., 8., -8., -6.], [3., 4., -4., -3.]])
        self.prediction = np.array([[6., 8., -12., -5.], [3., 4., -3., -4.]])
        self.truth = np.array([[12., 5., -12., -5.], [8., 6., -6., -8.]])
        self.contract = {"architecture": "fixture", "validation_cutoff_percent": 95., "seed": 731205,
                         "split_ids": {"test": ["intact-000152"]}}
        self.enterContext(patch.object(screen, "SOURCE_SHA256", self.digest))
        self.enterContext(patch.object(screen, "ThermalStudyCase", return_value=self.study))
        self.enterContext(patch.object(screen, "load_residual", return_value=(Mock(), self.contract)))
        self.enterContext(patch.object(screen, "scheduled_inputs", side_effect=lambda *_: (
            np.array([[1.], [2.]]), self.prior, self.study.base, np.array([10.]), {"demand_mw": 50.}
        )))
        self.predict_terminals = self.enterContext(patch.object(screen, "predict_terminals", return_value=self.prediction))
        self.target_reader = self.enterContext(patch.object(screen, "terminal_targets", return_value=self.truth))

    def test_predictions_precede_ac_and_rejected_dispatch_has_no_reference(self) -> None:
        with patch.object(screen, "solve") as solve:
            initial = screen.predict(self.checkpoint, self.source, 731205, 152)
            np.testing.assert_array_equal(self.predict_terminals.call_args.kwargs["branch_rows"], [9, 2])
            solve.assert_not_called()
            self.target_reader.assert_not_called()
            self.assertEqual(initial.model_group_membership.tolist(), ["test", "test"])
            self.assertEqual(initial.matpower_branch_row_1based.tolist(), [9, 2])
            self.assertEqual(initial.predicted_s_to_mva.tolist(), [13., 5.])
            self.assertEqual(initial.predicted_p_to_mw.tolist(), [-12., -3.])
            self.assertEqual(initial.predicted_active_loss_mw.tolist(), [-6., 0.])
            self.assertEqual(initial.gnn_negative_active_loss.tolist(), [True, False])
            self.assertEqual(initial.predicted_loading_percent.tolist(), [130., 62.5])
            self.assertEqual(initial.gnn_alarm.tolist(), [True, False])

            solve.side_effect = lambda net, units, p, rec: rec.update(status="ac_nonconverged")
            rejected = screen.predict(self.checkpoint, self.source, 731205, 152, verify_ac=True)
            self.target_reader.assert_not_called()
            self.assertTrue(rejected.filter(regex="^verified_ac_").isna().all().all())
            self.assertEqual(rejected.verification_status.unique().tolist(), ["ac_nonconverged"])
            pd.testing.assert_frame_equal(initial.filter(like="predicted_"), rejected.filter(like="predicted_"))
            _, plotted = screen_values(rejected, "transmission_thermal", self.digest)
            self.assertEqual(plotted.loc["branch:9", "Screen"], "GNN alert")
            self.assertNotIn("AC loading (% rating A)", plotted)

    def test_opt_in_regression_shows_verified_terminal_powers_and_uses_physical_limit_on_map(self) -> None:
        page = Path(__file__).resolve().parents[1] / "pages/4_Transmission_thermal.py"
        with patch.dict(os.environ, {"GNN_STUDY_DIR": str(self.root)}), \
                patch.object(activs_source, "SOURCE_SHA256", self.digest), \
                patch.object(screen, "solve", side_effect=lambda net, units, p, rec: rec.update(status="accepted")):
            app = AppTest.from_file(str(page), default_timeout=45).run()
            selector = app.radio(key="tx_thermal_model")
            self.assertEqual(selector.value, "Overload classifier")
            selector.set_value("Terminal-flow regression (research)").run()
            app.checkbox[0].check().run()
            app.button[0].click().run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual([metric.value for metric in app.metric], ["31.250 pp", "46.250 pp"])
            summary = app.dataframe[0].value
            self.assertEqual(summary["Missed overloads"].tolist(), [1, 1, 2])
            table = app.dataframe[1].value
            self.assertEqual(table["AC from (MW)"].tolist(), [12., 8.])
            self.assertEqual(table["GNN to (MVA)"].tolist(), [13., 5.])
            self.assertEqual(table["AC loading (% rate A)"].tolist(), [130., 125.])
            app.selectbox[0].set_value("Negative active-loss estimate").run()
            flagged = app.dataframe[1].value
            self.assertEqual(flagged["MATPOWER branch row (1-based)"].tolist(), [9])
            self.assertEqual(flagged["AC active loss (MW)"].tolist(), [0.])
            self.assertEqual(flagged["GNN active loss (MW)"].tolist(), [-6.])
            _, rows = app.session_state.activs_thermal_screen
            _, plotted = screen_values(rows, "transmission_thermal", self.digest)
            self.assertEqual(plotted.loc["branch:2", "Screen"], "Missed violation")
            self.assertEqual(plotted.loc["branch:9", "GNN to (MW)"], -12.)
            app.radio(key="tx_thermal_model").set_value("Overload classifier").run()
            self.assertFalse(app.dataframe)

    def test_negative_loss_tolerance_preserves_small_signed_values(self) -> None:
        self.prediction[:, 0] = 0.
        self.prediction[:, 2] = [-0.01, -0.0101]
        result = screen.predict(self.checkpoint, self.source, 731205, 152)
        self.assertEqual(result.predicted_active_loss_mw.tolist(), [-0.01, -0.0101])
        self.assertEqual(result.gnn_negative_active_loss.tolist(), [False, True])

    def test_residual_study_bookmark_selects_its_model_or_identifies_the_missing_artifact(self) -> None:
        launcher = Path(__file__).resolve().parents[1] / "app_streamlit_gnn_powergrid.py"
        with patch.dict(os.environ, {"GNN_STUDY_DIR": str(self.root)}), patch.object(activs_source, "SOURCE_SHA256", self.digest):
            app = AppTest.from_file(str(launcher), default_timeout=60)
            app.query_params.update(study="tx-thermal-residual", case="raw3")
            app.run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual(app.radio(key="aeg_graph_study").value, "Transmission thermal")
            self.assertEqual(app.radio(key="tx_thermal_model").value, "Terminal-flow regression (research)")
            self.checkpoint.unlink()
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(any("regression checkpoint is unavailable" in item.value for item in app.warning))
