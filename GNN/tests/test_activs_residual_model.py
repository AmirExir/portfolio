"""Deterministic engineering, preprocessing, and cached GraphSAGE training checks."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from GNN.activs_residual_metrics import score_terminals
from GNN.activs_residual_training import Groups, Prepared, _correction, _ridge
from GNN.activs_thermal_residual import TerminalResidualSAGE, branch_order_hash, predict_terminals


class TerminalModelTests(unittest.TestCase):
    def test_signed_branch_flow_and_loading_including_receiving_end(self) -> None:
        rates = np.array([100.0, 200.0, 100.0])
        pq = np.array([[[60, 80, -58, -50], [3, 4, -126, -168], [0, 0, 0, 0]]], dtype=float)
        estimate = pq.copy()
        estimate[0, 1, 2:] = [-114, -152]
        score = score_terminals(pq, estimate, rates, 94)
        self.assertEqual(score["fixed_100"]["positives"], 1)
        self.assertEqual(score["fixed_100"]["fn"], 1)
        self.assertEqual(score["validation_threshold"]["tp"], 1)
        self.assertEqual(score["validation_threshold"]["fp"], 1)
        self.assertEqual(score["near_limit_observations"], 2)
        self.assertAlmostEqual(score["loading_mae_pp"], 10 / 3)
        self.assertAlmostEqual(score["near_limit_mae_pp"], 5)
        self.assertEqual(score["per_terminal_mae"]["q_to_mvar"], 16/3)

    def test_zero_network_returns_prior_and_checks_source_order(self) -> None:
        rates = np.array([40., 90., 15.])
        raw = np.array([[12., 3., -11., -1.], [-44., 9., 46., -8.], [0., 10., 1., -9.]])
        x = np.array([[1, 2], [4, 5], [1, 0]], dtype=np.float32)
        edges = np.array([[0, 1], [1, 0]])
        source_ids = np.array([2, 1, 3])
        model = TerminalResidualSAGE(features=2, affine_rows=3)
        model.branch_order_sha256 = branch_order_hash(source_ids)
        np.testing.assert_array_equal(predict_terminals(model, x, edges, raw, rates, branch_rows=source_ids), raw)
        with self.assertRaisesRegex(ValueError, "ordering"):
            predict_terminals(model, x, edges, raw, rates, branch_rows=source_ids[::-1])
        with torch.no_grad():
            model.output.bias.copy_(torch.tensor([1., -2., 3., -4.]))
        np.testing.assert_allclose(predict_terminals(model, x, edges, raw, rates, branch_rows=source_ids),
                                   raw + rates[:, None] / 100 * [1, -2, 3, -4])

    def test_training_cache_matches_pyg_and_isolates_graphs_in_a_batch(self) -> None:
        rng = np.random.default_rng(24)
        x = torch.tensor(rng.normal(size=(3, 4, 5)), dtype=torch.float32)
        p = rng.normal(size=(3, 4, 4))
        edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])
        model = TerminalResidualSAGE(5)
        with torch.no_grad():
            model.output.weight.fill_(0.1)
        mean, scale = x.mean((0, 1)), x.std((0, 1))
        model.feature_mean.copy_(mean)
        model.feature_scale.copy_(scale)
        prepared = Prepared.build(Groups(x, p, p), mean, scale, edges, np.ones(4), torch.device("cpu"))
        expected = torch.stack([model(g, edges) for g in x])
        torch.testing.assert_close(_correction(model, prepared, slice(None)), expected)

    def test_branchwise_linear_reference_preserves_distinct_slopes_and_constant_features(self) -> None:
        x = np.zeros((160, 2, 2))
        x[:, :, 0] = np.linspace(-3, 3, len(x))[:, None]
        x[:, :, 1] = [1, 2]
        y = np.repeat((x[:, :, :1] * np.array([1, -3])[None, :, None]) + 2, 4, axis=2)
        per_branch, intercept = _ridge(x, y, True)
        np.testing.assert_allclose(per_branch[:, 0, 0], np.array([1., -3.]) * 160/161, atol=1e-6)
        np.testing.assert_allclose(intercept, np.full((2, 4), 2.0), atol=1e-6)
        np.testing.assert_allclose(per_branch[:, 1], 0.0)


if __name__ == "__main__":
    unittest.main()
