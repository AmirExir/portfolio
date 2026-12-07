"""Exercise public-feeder screening through its Streamlit page."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest
import torch

from GNN.ac_benchmark import generate_study
from GNN.residual_screen import fit_screen, save_screen
from GNN.study_charts import feeder_voltage_map, verified_feeder_plot

PAGE = Path(__file__).resolve().parents[1] / 'pages' / '1_Feeder_screen.py'


class FeederPageTests(unittest.TestCase):
    def test_verified_plot_preserves_equipment_ids_and_error_direction(self) -> None:
        rows = pd.DataFrame({"entity_id": ["line 1", "line 2", "line 3", "line 4"],
                             "ac_loading_percent": [98., 102., 99., 105.],
                             "predicted_loading_percent": [97., 104., 101., 94.],
                             "ac_violation": [False, True, False, True],
                             "point_violation": [False, True, True, False]})
        plot = verified_feeder_plot(rows, "thermal")
        observations = {series.name: (list(series.text), list(series.x), list(series.y)) for series in plot.data}
        self.assertEqual(observations["Missed"], (["line 4"], [105.], [94.]))
        self.assertEqual(observations["False alert"], (["line 3"], [99.], [101.]))
        self.assertIn("rated current", plot.layout.yaxis.title.text)

    def test_spatial_decisions_follow_source_bus_identity(self) -> None:
        rows = pd.DataFrame({"entity_id": ["bus:9", "bus:7"], "ac_vm_pu": [.94, 1.0], "predicted_vm_pu": [.97, 1.0],
                             "ac_violation": [True, False], "point_violation": [False, False]})
        positions = pd.DataFrame({"x": [2., 3.], "y": [4., 5.]}, index=["bus:7", "bus:9"])
        layout = positions, [2., 3.], [4., 5.]
        missed = next(series for series in feeder_voltage_map(rows, layout).data if series.name == "Missed")
        self.assertEqual((list(missed.text), list(missed.x), list(missed.y)), (["bus:9"], [3.], [5.]))
        with self.assertRaisesRegex(ValueError, "bus identities"):
            feeder_voltage_map(rows.iloc[:1], layout)

    def test_missing_or_invalid_checkpoint_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'GNN_SCREEN_DIR': tmp}):
            app = AppTest.from_file(str(PAGE)).run()
            self.assertFalse(app.exception)
            self.assertIn('GNN_SCREEN_DIR', app.info[0].value)
            (Path(tmp) / 'bad.gmodel').write_bytes(b'invalid')
            app.run()
            self.assertFalse(app.exception)
            self.assertIn('Cannot use checkpoint', app.error[0].value)
            self.assertFalse(app.button)

    @unittest.skipUnless(importlib.util.find_spec('pandapower'), 'requires optional GNN/requirements-ac.txt')
    def test_verified_results_reset_cache_and_failure(self) -> None:
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        study = generate_study('cigre_mv', 10, 707)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'GNN_SCREEN_DIR': tmp}):
            for mode in ('voltage', 'thermal'):
                screen, _ = fit_screen(study.graphs[mode], 1, 30)
                save_screen(Path(tmp) / f'{mode}.gmodel', screen, 'cigre_mv', mode, study.metadata['source_case_sha256'])
            app = AppTest.from_file(str(PAGE), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox[0].options, ['thermal.gmodel', 'voltage.gmodel'])
            app.checkbox[0].set_value(True).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn('AC reference (% of rated current)', app.dataframe[0].value.columns)
            self.assertEqual([m.value for m in app.metric if m.label == 'Equipment scored'], ['14'])
            self.assertEqual(len(app.get('plotly_chart')), 1)
            self.assertEqual(len(app.get('download_button')), 1)
            with patch('GNN.predict_radial.predict_feeder', side_effect=AssertionError('unexpected solve')):
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.dataframe), 1)
            app.number_input[1].set_value(3).run()
            self.assertFalse(app.dataframe)
            self.assertFalse(app.get('plotly_chart'))
            self.assertFalse(app.get('download_button'))
            app.selectbox[0].select('voltage.gmodel').run()
            app.checkbox[0].set_value(False).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn('Prediction (pu)', app.dataframe[0].value.columns)
            self.assertNotIn('AC reference (pu)', app.dataframe[0].value.columns)
            self.assertFalse(app.get('plotly_chart'))
            app.checkbox[0].check().run()
            app.button[0].click().run()
            next(r for r in app.radio if r.label == "Voltage comparison").set_value("Feeder topology").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("plotly_chart")), 1)
            self.assertTrue(any("source bus coordinates" in caption.value for caption in app.caption))
            with patch('GNN.predict_radial.predict_feeder', side_effect=ValueError('scenario fault')):
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertIn('scenario fault', app.error[0].value)
                self.assertFalse(app.dataframe)
                self.assertNotIn('feeder_result', app.session_state)
            # Same filename, new bytes must invalidate the cached contract.
            (Path(tmp) / 'voltage.gmodel').write_bytes(b'corrupt')
            app.run()
            self.assertFalse(app.exception)
            self.assertIn('Cannot use checkpoint', app.error[0].value)
            self.assertFalse(app.button)


if __name__ == '__main__':
    unittest.main()
