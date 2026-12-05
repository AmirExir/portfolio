"""Regression tests for group-independent calibration and physical prediction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from GNN.radial_features import BUS_FEATURES
from GNN.residual_screen import (
    _corrected, _review_radius, _sample, fit_screen, interval_flags, load_screen, predict_values,
    save_screen, score_screen,
)


def graphs() -> list[Data]:
    """Small synthetic graph family with a known signed residual."""
    result = []
    for i in range(50):
        estimate = torch.tensor([1.00, 1.04 + i / 5000], dtype=torch.float64)
        x = torch.full((2, len(BUS_FEATURES)), i / 50)
        x[:, -1] = estimate
        target = estimate + 0.003
        result.append(Data(x=x, edge_index=torch.tensor([[1, 0], [0, 1]]), y=(target > 1.05).long(),
                           physics_estimate=estimate, physical_target=target, feature_names=BUS_FEATURES,
                           scenario_id=str(i), split_group_id=str(i // 2)))
    return result


class ResidualScreenTests(unittest.TestCase):
    def test_calibration_works_in_physical_units_and_accounts_for_finite_sample_size(self) -> None:
        self.assertEqual(_review_radius([.4, .2, .1, .3], .8), .4)
        self.assertIsNone(_review_radius([.4, .2, .1, .3], .9))
        np.testing.assert_array_equal(interval_flags(np.array([.95, 1., 1.05]), 0, "voltage"),
                                      [False, False, False])
        np.testing.assert_array_equal(interval_flags(np.array([98., 99.]), 2, "thermal"), [False, True])
        self.assertTrue(interval_flags(np.array([1.0]), None, "voltage")[0])

    def test_group_split_boundary_batching_and_checkpoint_round_trip(self) -> None:
        torch.set_num_threads(1)
        samples = graphs()
        screen, held = fit_screen(samples, epochs=3, seed=8, coverage=.5)
        groups = [set(v) for v in screen.report["split_groups"].values()]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        targets = [g.physical_target.clone() for g in held]
        # Holdout labels cannot influence fitting, checkpoint choice or calibrated band.
        for g in held:
            g.physical_target += 0.12
        alternative, _ = fit_screen(samples, epochs=3, seed=8, coverage=.5)
        self.assertEqual(alternative.report, screen.report)
        for g, y in zip(held, targets):
            g.physical_target = y
        with TemporaryDirectory() as directory:
            path = Path(directory) / "voltage.gmodel"
            save_screen(path, screen, "cigre_mv", "voltage", "a" * 64)
            restored, contract = load_screen(path)
            self.assertEqual(contract["source_case_sha256"], "a" * 64)
            with self.assertRaises(FileExistsError):
                save_screen(path, screen, "cigre_mv", "voltage", "a" * 64)
        g = held[0]
        np.testing.assert_equal(predict_values(screen, g.x, g.edge_index, g.physics_estimate, g.feature_names),
                                predict_values(restored, g.x, g.edge_index, g.physics_estimate, g.feature_names))
        batch = Batch.from_data_list([_sample(g) for g in held])
        for use_context in (False, True):
            restored.model.use_context = use_context
            together = _corrected(restored.model, batch)
            by_scenario = torch.cat([_corrected(restored.model, _sample(g)) for g in held])
            torch.testing.assert_close(together, by_scenario)
        metrics = score_screen(screen, held, "voltage")
        self.assertEqual(metrics["entities"], 2 * len(held))
        self.assertIn("false_negatives", metrics["corrected"])
