"""Offline tests for the annual-profile mapping and event counts."""
import unittest

import numpy as np
import pandas as pd

from GNN.chronological_feeder import CAPACITY, LOAD, SOLAR, _increment, profile_factors


class ChronologicalFeederTests(unittest.TestCase):
    def setUp(self) -> None:
        dates = pd.date_range("2018-01-01", "2019-01-01 02:00", freq="h", tz="UTC")
        self.raw = pd.DataFrame({"utc_timestamp": dates, LOAD: 80., SOLAR: 0., CAPACITY: 10.})
        self.raw.loc[0, LOAD] = 100.

    def test_prior_peak_missing_hours_and_unclipped_factors(self) -> None:
        self.raw.loc[len(self.raw) - 3, [LOAD, SOLAR]] = [110., 12.]
        self.raw.loc[len(self.raw) - 1, CAPACITY] = np.nan
        frame, peak = profile_factors(self.raw, 2019)
        self.assertEqual(peak, 100.)
        self.assertEqual(len(frame), 8760)
        self.assertEqual(frame.iloc[0].load_factor, 1.1)
        self.assertEqual(frame.iloc[0].pv_factor, 1.2)
        self.assertEqual(frame.iloc[1].pv_factor, 0.)
        self.assertTrue(pd.isna(frame.iloc[2].pv_factor))
        self.assertTrue(frame.iloc[3].isna().all())

    def test_invalid_time_series_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            profile_factors(pd.concat([self.raw, self.raw.iloc[:1]]), 2019)
        with self.assertRaisesRegex(ValueError, "preceding calendar year"):
            profile_factors(self.raw.iloc[1:], 2019)
        self.raw.loc[len(self.raw) - 1, CAPACITY] = 0.
        with self.assertRaisesRegex(ValueError, "capacity/load"):
            profile_factors(self.raw, 2019)

    def test_entity_event_counts_and_current_error_units(self) -> None:
        reference = np.array([100., 101., 102.])
        pred = np.array([101., 102., 100.])
        metrics = {}
        _increment(metrics, "2019-01", reference, {"gnn_point": pred, "gnn_review_band": pred},
                   "thermal", np.array([True, True, True]))
        block = metrics["2019-01"]
        self.assertEqual((block["entities"], block["positive_entities"]), (3, 2))
        point = block["screens"]["gnn_point"]
        self.assertEqual((point["tp"], point["fp"], point["fn"]), (1, 1, 1))
        self.assertEqual(point["sum_abs_error"], 4.)
        self.assertEqual(point["max_abs_error"], 2.)
        self.assertEqual(block["screens"]["gnn_review_band"], {"tp": 2, "fp": 1, "fn": 0})
