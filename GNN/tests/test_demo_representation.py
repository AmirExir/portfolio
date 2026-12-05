"""Regression checks for the verified mirror layout and the legacy comparison."""
import unittest

import pandas as pd
import torch

from GNN.data_pipeline import _first_demo_block, load_csv_graphs


class DemoRepresentationTests(unittest.TestCase):
    def test_mirrors_preserve_distinct_parallel_records_and_refuse_disagreement(self) -> None:
        forward = pd.DataFrame({"from_bus": ["1", "1"], "to_bus": ["2", "2"], "x_pu": [0.1, 0.2]})
        reverse = forward.rename(columns={"from_bus": "to_bus", "to_bus": "from_bus"})
        complete = pd.concat((forward, reverse), ignore_index=True)
        pd.testing.assert_frame_equal(_first_demo_block(complete), forward)
        complete.loc[3, "x_pu"] = 0.3
        with self.assertRaisesRegex(ValueError, "matching"):
            _first_demo_block(complete)

    def test_corrected_thermal_input_has_one_observation_and_joined_source_dispatch(self) -> None:
        physical = load_csv_graphs("thermal")
        original = load_csv_graphs("thermal", legacy_demo=True)
        self.assertEqual(sum(g.num_nodes for g in physical), 34212)
        self.assertEqual(sum(g.num_nodes for g in original), 68424)
        self.assertEqual(sum(g.excluded_open_branches for g in physical), 388)
        for graph, legacy in zip(physical, original, strict=True):
            n = graph.num_nodes
            torch.testing.assert_close(graph.y, legacy.y[:n])
            torch.testing.assert_close(graph.y, legacy.y[n:])
            self.assertEqual(len(graph.feature_names), 6)
            self.assertEqual(legacy.graph_contract_id, "legacy_demo_v1")
            self.assertEqual(graph.graph_contract_id, "paired_demo_v2")
            self.assertEqual(graph.baseline_entity_keys, legacy.baseline_entity_keys[:n])
