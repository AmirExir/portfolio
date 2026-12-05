"""Replay a documented operating point using only the versioned example files."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from GNN.demo_assets import screen_directory
from GNN.predict_activs import predict
from GNN.predict_activs_thermal import predict as predict_thermal
from GNN.predict_radial import predict_feeder


DEMO = Path(__file__).resolve().parents[1] / 'demo'


class PublicDemoTests(unittest.TestCase):
    def test_explicit_directories_are_respected(self) -> None:
        with patch.dict(os.environ, {'GNN_STUDY_DIR': '/example/study', 'GNN_SCREEN_DIR': '/example/feeder'}):
            self.assertEqual(screen_directory('ieee'), Path('/example/study/ieee'))
            self.assertEqual(screen_directory('feeder'), Path('/example/feeder'))

    def test_voltage_walkthrough_against_independent_ac(self) -> None:
        grid = DEMO / 'ieee'
        rows = predict(grid / 'activsg2000-prior-voltage.gmodel', grid / 'case_ACTIVSg2000.m',
                       seed=12345, index=0, condition='line-open', verify_ac=True)
        self.assertEqual(set(rows.verification_status), {'solved_within_study_acceptance'})
        p, v = rows.predicted_voltage_violation, rows.verified_voltage_violation
        self.assertEqual((len(rows), int((p & v).sum()), int((p & ~v).sum()), int((~p & v).sum())),
                         (1551, 35, 32, 8))

    def test_intact_thermal_walkthrough_against_independent_ac(self) -> None:
        grid = DEMO / 'ieee'
        rows = predict_thermal(grid / 'thermal' / 'activsg2000-thermal.gmodel', grid / 'case_ACTIVSg2000.m',
                               seed=890123, index=1, verify_ac=True)
        self.assertEqual(set(rows.verification_status), {'accepted'})
        self.assertEqual((len(rows), int(rows.verified_ac_thermal_violation.sum()), int(rows.gnn_alarm.sum()),
                          int(rows.dc_validation_alarm.sum())), (3206, 0, 6, 0))

    def test_both_feeder_packages_score_the_original_equipment(self) -> None:
        for mode, expected_rows in [('voltage', 320), ('thermal', 318)]:
            with self.subTest(mode=mode):
                rows = predict_feeder(DEMO / 'feeder' / f'mv_oberrhein-{mode}.gmodel', 'mv_oberrhein',
                                      seed=302, scenario_index=0, verify_ac=True)
                self.assertEqual(len(rows), expected_rows)
                self.assertTrue(rows.entity_id.is_unique)
                self.assertFalse(rows.ac_violation.isna().any())
