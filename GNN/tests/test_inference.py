"""Verify checkpoint portability and label-free predictions through the CSV path."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
import pandas as pd
import torch

from GNN.data_pipeline import load_csv_graphs
from GNN.gnn_clean import ARCHITECTURES, train_gnn_multi_graph
from GNN.model_artifact import package_model, read_model
from GNN.predict import predict_scenarios
from GNN.output_files import new_output
from GNN.tests.test_provenance import write_fixture


def forecast_snapshot(raw: Path, target: Path) -> dict:
    """Construct one pre-study scenario with leading zeros and no solved outcomes."""
    manifest = json.loads((raw / "study_manifest.json").read_text())
    for filename, outcomes in (("bus_scenarios.csv", ["voltage_pu", "voltage_class"]),
                               ("edge_scenarios.csv", ["flow_mva", "thermal_class"])):
        data = pd.read_csv(raw / filename)
        data = data.loc[data.scenario == 0].drop(columns=outcomes)
        data["scenario"] = "001"
        if "bus" in data:
            data["bus"] = ["01", "02"]
        else:
            data["from_bus"], data["to_bus"], data["branch_id"] = "01", "02", "007"
        data.to_csv(target / filename, index=False)
        manifest["source_hashes"][filename] = sha256((target / filename).read_bytes()).hexdigest()
    scenario = manifest["scenarios"]["0"]
    for key in ("executed_at", "solver_version", "solver_converged", "split_group_id"):
        scenario.pop(key)
    manifest["scenarios"] = {"001": scenario}
    (target / "prediction_manifest.json").write_text(json.dumps(manifest))
    return manifest


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_simulation_outcomes_are_unnecessary_and_scores_match_checkpoint(self) -> None:
        with TemporaryDirectory() as directory, TemporaryDirectory() as forecast:
            raw, target = Path(directory), Path(forecast)
            write_fixture(raw)
            original = forecast_snapshot(raw, target)
            for mode in ("voltage", "thermal"):
                train = load_csv_graphs(mode, raw)
                prediction = load_csv_graphs(mode, target, prediction_inputs=True)[0]
                self.assertIsNone(prediction.y)
                torch.testing.assert_close(prediction.x, train[0].x)
                for architecture in ARCHITECTURES:
                    with self.subTest(mode=mode, architecture=architecture):
                        model, history = train_gnn_multi_graph(train, epochs=1, model_type=architecture)
                        package = package_model(model, history.attrs["evaluation"], mode)
                        artifact = raw / "model.gmodel"
                        artifact.write_bytes(package)
                        scores = predict_scenarios(artifact, target)
                        expected = model.cpu().eval()(train[0].x, train[0].edge_index).softmax(dim=1).detach().numpy()
                        np.testing.assert_allclose(scores.filter(regex="^score_class_").to_numpy(), expected, atol=1e-6)
                        self.assertEqual(scores.entity_id.tolist(), ["01", "02"] if mode == "voltage" else ["007"])
                        self.assertTrue((scores.scenario == "001").all())
                        self.assertTrue((scores.model_sha256 == sha256(package).hexdigest()).all())
            manifest = target / "prediction_manifest.json"
            original["scenarios"]["001"]["rating_basis"] = "emergency"
            manifest.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "Unseen"):
                predict_scenarios(artifact, target)
            original["scenarios"]["001"]["rating_basis"] = "normal"
            original["class_thresholds"]["thermal"][0] = 49
            manifest.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "criteria"):
                predict_scenarios(artifact, target)

    def test_output_publication_cleans_incomplete_and_preserves_concurrent_results(self) -> None:
        with TemporaryDirectory() as directory:
            target = Path(directory) / "predictions.csv"
            with self.assertRaises(ValueError):
                with new_output(target) as temporary:
                    temporary.write_text("incomplete")
                    raise ValueError("failed validation")
            self.assertFalse(target.exists())
            with self.assertRaises(FileExistsError):
                with new_output(target) as first:
                    first.write_text("first")
                    with new_output(target) as second:
                        second.write_text("second")
            self.assertEqual(target.read_text(), "second")
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_malformed_model_and_state_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_fixture(root)
            model, history = train_gnn_multi_graph(load_csv_graphs("voltage", root), epochs=1)
            package = package_model(model, history.attrs["evaluation"], "voltage")
        with self.assertRaisesRegex(ValueError, "Invalid model package"):
            read_model(b"unrecognized")
        for bad_scale in (b"short", np.zeros(model.feature_scale.numel(), dtype="<f4").tobytes()):
            modified = BytesIO()
            with zipfile.ZipFile(BytesIO(package)) as original, zipfile.ZipFile(modified, "w") as changed:
                for member in original.namelist():
                    changed.writestr(member, bad_scale if member == "state/feature_scale" else original.read(member))
            with self.assertRaisesRegex(ValueError, "tensor size|scales must be positive"):
                read_model(modified.getvalue())


if __name__ == "__main__":
    unittest.main()
