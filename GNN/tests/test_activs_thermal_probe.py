"""Power balance, rare-event metrics and split-integrity regressions."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from GNN.activs_source import SOURCE_SHA256
from GNN.activs_thermal_learning import read_trials, summarize_scores
from GNN.activs_thermal_probe import allocate, summarize


class ThermalTests(unittest.TestCase):
    def test_bounded_participation_redistributes_at_both_limits(self):
        p = np.array([0., 5., 4.])
        lo, hi = np.array([0., 0., 4.]), np.array([2., 10., 4.])
        weights = np.array([2., 1., 1000.])
        self.assertTrue(np.allclose(allocate(p, lo, hi, weights, 6), [2., 9., 4.]))
        self.assertTrue(np.allclose(allocate(p, lo, hi, weights, -2), [0., 3., 4.]))
        np.testing.assert_array_equal(p, [0., 5., 4.])
        with self.assertRaisesRegex(ValueError, "reserve"):
            allocate(p, lo, hi, weights, 8)
        with self.assertRaises(ValueError):
            allocate(p, lo, hi, weights, float("nan"))

    def test_voltage_and_ac_rejections_have_distinct_denominators(self):
        rows = [dict(status="ac_nonconverged"),
                dict(status="accepted", monitored_branches=2, thermal_flags=1, voltage_flags=1, max_loading_percent=102),
                dict(status="accepted", monitored_branches=2, thermal_flags=0, voltage_flags=0, max_loading_percent=99)]
        result = summarize(rows)
        self.assertEqual(result["accepted"]["positive_branch_observations"], 1)
        self.assertEqual(result["accepted"]["monitored_branch_observations"], 4)
        self.assertEqual(result["also_in_voltage_band"]["positive_scenarios"], 0)
        self.assertEqual(result["also_in_voltage_band"]["monitored_branch_observations"], 2)

    def test_branch_and_operating_point_detection_are_distinct(self):
        truth = np.array([[0,1,1],[0,0,0],[0,0,1]])
        prediction = np.array([[0,0,1],[1,0,0],[0,1,0]],dtype=bool)
        result = summarize_scores(truth, prediction.astype(float), prediction)
        self.assertEqual(result["confusion_matrix"], [[4,2],[2,1]])
        self.assertEqual(result["positive_groups_with_at_least_one_correct_branch"],1)
        self.assertEqual(result["distinct_overloaded_branches"],2)
        self.assertEqual(result["negative_groups_with_any_false_alarm"],1)

    def test_shards_require_consecutive_independent_groups(self):
        result = dict(source=dict(case_sha256=SOURCE_SHA256), seed=3, software={"solver":"fixture"},
                      groups=2, probe_source_sha256="fixture", records=[dict(index=0),dict(index=0)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shard.json"
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "duplicates"):
                read_trials([path])
