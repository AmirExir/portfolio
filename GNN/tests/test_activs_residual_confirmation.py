"""Independent dispatch comparison and operating-threshold checks."""
import unittest

import numpy as np

from GNN.activs_residual_confirmation import _cohort_results, paired_error_interval


class ConfirmationTests(unittest.TestCase):
    def test_positive_reduction_uses_one_paired_value_per_dispatch(self) -> None:
        delta = np.array([0.25, 0.75, 2.0])
        first = paired_error_interval(delta)
        self.assertEqual(first["mean_dc_minus_residual_mae_pp"], 1.0)
        self.assertEqual(first, paired_error_interval(delta))
        self.assertEqual(paired_error_interval(delta[:1])["percentile_95_interval_pp"], [0.25, 0.25])
        with self.assertRaises(ValueError):
            paired_error_interval(delta[:, None])

    def test_fixed_and_review_alarms_keep_distinct_operating_points(self) -> None:
        # The far terminal sets circuit 1 loading; circuit 2 is exactly at its rating.
        ac = np.array([[50., 0., -105., 0.], [100., 0., -99., 0.]])
        dc = np.array([[50., 0., -96., 0.], [98., 0., -97., 0.]])
        model = np.array([[50., 0., -104., 0.], [100., 0., -99., 0.]])
        sample = (ac, dc, model, np.array([0.9, 0.8]))
        metrics = _cohort_results([sample], np.array([100., 100.]), 99.0,
                                  {"validation_cutoff": 0.85, "dc_validation_cutoff_percent": 97.0})
        self.assertEqual(metrics["dc"]["fixed_100"]["fn"], 1)
        self.assertEqual(metrics["residual"]["fixed_100"]["f1"], 1.0)
        self.assertEqual(metrics["residual"]["validation_threshold"]["fp"], 1)
        self.assertEqual(metrics["previous_classifier"]["fp"], 0)
        self.assertEqual(metrics["residual"]["loading_mae_pp"], 0.5)
        self.assertEqual(metrics["paired_loading_error"]["mean_dc_minus_residual_mae_pp"], 5.0)
