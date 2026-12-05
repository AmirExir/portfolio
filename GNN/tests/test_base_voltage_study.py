"""Prior-voltage availability, fit/test isolation and validation-only cutoff checks."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch_geometric.data import Data

from GNN.base_voltage_study import _scores, compare, reference_features, validation_cutoff
from GNN.base_voltage_study import ADDITIONAL
from GNN.activs_model import load_model, save_model
from GNN.gnn_clean import ResidualSAGE, split_scenarios
from GNN.ieee_benchmark import BUS_FEATURES
from GNN.predict_activs import decision


class BaseVoltageTests(unittest.TestCase):
    def test_numeric_checkpoint_round_trip_and_inclusive_threshold(self):
        names = BUS_FEATURES + ADDITIONAL
        torch.manual_seed(17)
        model = ResidualSAGE(len(names), num_classes=2).eval()
        selected = {"features": names, "best_epoch": 3, "validation_cutoff": 0.8}
        study = {"seed": 5, "epochs": 4, "selection": "test fixture", "split_groups": {"train": ["g"]}}
        x = torch.arange(2 * len(names), dtype=torch.float32).reshape(2, -1)
        edges = torch.tensor([[0, 1], [1, 0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.gmodel"
            sha = save_model(path, model, selected, study)
            restored, meta = load_model(path)
            self.assertEqual(meta["artifact_sha256"], sha)
            self.assertEqual(meta["criteria"]["nominal_kv_exclusive_min"], 100)
            torch.testing.assert_close(restored(x, edges), model(x, edges), atol=0, rtol=0)
            self.assertEqual(decision(np.array([0.799999, 0.8, 0.81]), meta["validation_cutoff"]).tolist(),
                             [False, True, True])
            with patch("GNN.activs_model.feature_hashes", return_value={}):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    load_model(path)

    def test_reference_features_depend_only_on_base_and_planned_schedule(self):
        base = np.array([1.0, 0.93])
        planned = np.array([[0, 0, 1], [4, 0.5, 0]])
        reference = np.array([[0, 0, 2], [5, 1, 0]])
        result = reference_features(base, reference, planned, True)
        np.testing.assert_allclose(result[:, 0], base)
        np.testing.assert_allclose(result[:, 1], [0.10, 0.03])
        np.testing.assert_allclose(result[:, 2], [0.05, 0.12])
        np.testing.assert_allclose(result[:, 3:], planned - reference)
        with self.assertRaisesRegex(ValueError, "reference voltages"):
            reference_features(base * np.nan, reference, planned, False)

    def test_validation_threshold_respects_recall(self):
        self.assertAlmostEqual(validation_cutoff(np.array([1, 1, 0, 0]), np.array([0.9, 0.6, 0.8, 0.1])), 0.6)
        with self.assertRaisesRegex(ValueError, "positive validation events"):
            validation_cutoff(np.zeros(2), np.array([0.5, 0.5]))

    def test_both_validation_decisions_precede_either_test_score(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        graphs = []
        for i in range(10):
            graphs.append(Data(x=torch.tensor([[float(i)], [1.0]]), y=torch.tensor([1, 0]),
                               edge_index=torch.tensor([[0, 1], [1, 0]]), scenario_id=f"{i}-intact",
                               split_group_id=str(i), monitor_mask=torch.tensor([True, True]), feature_names=["load"],
                               reference_context=torch.ones((2, 6)), reference_alarm=torch.tensor([True, False])))
        ix = split_scenarios(graphs, seed=0)
        validation = [graphs[i].scenario_id for i in ix["validation"]]
        test = [graphs[i].scenario_id for i in ix["test"]]
        seen = []
        def traced_scores(model, items):
            seen.append([g.scenario_id for g in items])
            return _scores(model, items)
        with patch("GNN.base_voltage_study._scores", side_effect=traced_scores):
            result = compare(graphs, epochs=1, seed=0)
        self.assertEqual(seen, [validation, validation, test, test])
        self.assertEqual(result["unchanged_base_voltage"]["accuracy"], 1.0)
        self.assertEqual(result["models"]["base_context"]["test_argmax"]["per_class"]["1"]["support"], 2.0)


if __name__ == "__main__":
    unittest.main()
