"""Verify fitting scope, entity alignment, held-out selection, and portable blending."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from GNN.data_pipeline import load_csv_graphs
from GNN.entity_history import blend_scores, training_history
from GNN.gnn_clean import train_gnn_multi_graph
from GNN.model_artifact import package_model, read_model
from GNN.predict import predict_scenarios, score_entities
from GNN.tests.test_inference import forecast_snapshot
from GNN.tests.test_provenance import write_fixture


class EquipmentHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_masks_alignment_and_unknown_case_fallback(self) -> None:
        train = Data(x=torch.ones(3, 1), y=torch.tensor([1, 0, 0]), monitor_mask=torch.tensor([True, True, False]),
                     baseline_entity_scope="case-a", baseline_entity_keys=["A", "B", "C"])
        counts, totals = training_history([train], 2)
        self.assertEqual(totals.tolist(), [1, 1])
        swapped = Data(x=train.x, baseline_entity_scope="case-a", baseline_entity_keys=["B", "A", "C"])
        base = np.array([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
        combined, matched = blend_scores(swapped, base, counts, 0.5)
        np.testing.assert_allclose(combined, [[0.6, 0.4], [0.35, 0.65], [0.4, 0.6]])
        np.testing.assert_equal(matched, [True, True, False])
        swapped.baseline_entity_scope = "case-b"
        combined, matched = blend_scores(swapped, base, counts, 1.0)
        np.testing.assert_equal(combined, base)
        self.assertFalse(matched.any())

    def test_training_split_frequencies_and_exported_label_free_predictions(self) -> None:
        with TemporaryDirectory() as directory, TemporaryDirectory() as prediction:
            root, target = Path(directory), Path(prediction)
            manifest = write_fixture(root)
            source = root / "bus_scenarios.csv"
            buses = pd.read_csv(source)
            # On this controlled fixture only the stable asset identity distinguishes classes.
            buses.loc[:, ["load_MW", "load_Mvar", "p_inj_mw", "q_inj_mvar"]] = 0
            buses["voltage_pu"] = np.where(buses.bus == 1, 0.89, 1.07)
            buses["voltage_class"] = np.where(buses.bus == 1, 0, 3)
            buses.to_csv(source, index=False)
            manifest["source_hashes"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
            (root / "study_manifest.json").write_text(json.dumps(manifest))
            graphs = load_csv_graphs("voltage", root)
            model, history = train_gnn_multi_graph(graphs, epochs=1, entity_history=True)
            report = history.attrs["evaluation"]
            blend = report["entity_history_blend"]
            self.assertGreater(blend["weight"], 0)
            self.assertEqual(blend["test"]["accuracy"], 1.0)
            self.assertEqual(sum(sum(values) for values in model.entity_history["counts"].values()),
                             2 * len(report["splits"]["train"]))
            package = package_model(model, report, "voltage")
            artifact = root / "selected.gmodel"
            artifact.write_bytes(package)
            restored, contract = read_model(package)
            self.assertEqual(contract["format_version"], 2)
            pd.testing.assert_frame_equal(score_entities(restored, graphs[0], "voltage"),
                                          score_entities(model.cpu(), graphs[0], "voltage"))
            pred_manifest = forecast_snapshot(root, target)
            # Different equipment IDs at a declared same source case exercise the GNN fallback.
            scored = predict_scenarios(artifact, target)
            self.assertFalse(scored.equipment_history_matched.any())
            self.assertFalse(scored.history_changed_gnn_class.any())
            for filename in ("bus_scenarios.csv", "edge_scenarios.csv"):
                frame = pd.read_csv(target / filename, dtype={"scenario": str})
                frame.to_csv(target / filename, index=False)  # match training IDs 1, 2
                pred_manifest["source_hashes"][filename] = hashlib.sha256((target / filename).read_bytes()).hexdigest()
            (target / "prediction_manifest.json").write_text(json.dumps(pred_manifest))
            scored = predict_scenarios(artifact, target)
            self.assertTrue(scored.equipment_history_matched.all())
            self.assertEqual(scored.predicted_class.tolist(), [0, 3])
            self.assertTrue(scored.history_changed_gnn_class.any())


if __name__ == "__main__":
    unittest.main()
