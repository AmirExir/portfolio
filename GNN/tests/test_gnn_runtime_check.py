"""Device discovery, model execution, and fail-closed accelerator qualification."""
import unittest
from unittest.mock import patch

import torch
import numpy as np

from GNN.gnn_device import available_devices, checked_device, execution_device
from GNN.gnn_runtime_check import verify_runtime


class RuntimeCheckTests(unittest.TestCase):
    def test_nonfinite_prediction_does_not_qualify_backend(self) -> None:
        with patch("GNN.predict_activs.voltage_scores", return_value=(
            np.array([np.nan]), None, np.array([230.0]),
        )), self.assertRaisesRegex(RuntimeError, "Non-finite GNN scores"):
            verify_runtime("cpu")

    def test_cpu_runs_packaged_public_case(self) -> None:
        result = verify_runtime("cpu")
        self.assertEqual(result["runtime"]["device"], "cpu")
        self.assertEqual(result["runtime"]["torch_version"], str(torch.__version__))
        self.assertEqual(result["monitored_buses"], 1551)
        self.assertEqual(len(result["model_sha256"]), 64)
        self.assertNotIn("cpu_comparison", result)

    @patch("torch.cuda.is_available", return_value=False)
    def test_missing_cuda_has_no_cpu_fallback(self, _) -> None:
        for version, message in ((None, "build without CUDA"), ("12.8", "nvidia-smi")):
            with self.subTest(version=version), patch.object(torch.version, "cuda", version):
                with self.assertRaisesRegex(ValueError, message):
                    verify_runtime("cuda")

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.get_device_name", return_value="test GPU")
    def test_cuda_discovery_and_hardware_identification(self, name, _) -> None:
        self.assertEqual(next(iter(available_devices())), "cuda")
        self.assertEqual(checked_device("cuda"), torch.device("cuda"))
        actual = torch.device("cuda:1")
        self.assertEqual(execution_device(actual)["hardware"], "test GPU")
        name.assert_called_with(actual)

    @unittest.skipUnless(torch.cuda.is_available() or torch.backends.mps.is_available(), "Accelerator required")
    def test_actual_accelerator_matches_cpu_on_monitored_buses(self) -> None:
        for device in available_devices().keys() - {"cpu"}:
            with self.subTest(device=device):
                report = verify_runtime(device)
                self.assertEqual(torch.device(report["runtime"]["device"]).type, device)
                self.assertEqual(report["cpu_comparison"]["differing_alerts"], 0)


if __name__ == "__main__":
    unittest.main()
