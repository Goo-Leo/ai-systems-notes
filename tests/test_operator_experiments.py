import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OPERATOR_ROOT = ROOT / "机器学习" / "算子"
sys.path.insert(0, str(OPERATOR_ROOT))

from _shared.operator_experiments import (  # noqa: E402
    artifact_path,
    benchmark,
    capabilities,
    compare_outputs,
    export_torch_model,
    onnx_node_types,
    run_ort,
    set_seed,
)


class AddModule(torch.nn.Module):
    def forward(self, x, y):
        return x + y


class OperatorExperimentTests(unittest.TestCase):
    def test_set_seed_is_deterministic(self):
        set_seed(7)
        first = (np.random.rand(3), torch.rand(3))
        set_seed(7)
        second = (np.random.rand(3), torch.rand(3))

        np.testing.assert_allclose(first[0], second[0])
        torch.testing.assert_close(first[1], second[1])

    def test_compare_outputs_reports_error_statistics(self):
        stats = compare_outputs(
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([1.0, 2.000001], dtype=np.float32),
        )

        self.assertLess(stats["max_abs_error"], 2e-6)
        self.assertIn("mean_abs_error", stats)
        self.assertIn("max_rel_error", stats)

    def test_benchmark_returns_positive_milliseconds(self):
        result = benchmark(lambda: np.arange(16).sum(), warmup=1, iterations=3)

        self.assertGreater(result["mean_ms"], 0)
        self.assertEqual(result["iterations"], 3)

    def test_capabilities_reports_cpu_and_optional_features(self):
        result = capabilities()

        self.assertTrue(result["torch"])
        self.assertTrue(result["onnx"])
        self.assertTrue(result["onnxruntime"])
        self.assertIn("cuda", result)
        self.assertIn("torchvision", result)

    def test_artifact_path_uses_operator_artifact_directory(self):
        path = artifact_path("tests/example.onnx")

        self.assertEqual(path.name, "example.onnx")
        self.assertEqual(path.parent.name, "tests")
        self.assertTrue(path.parent.exists())

    def test_add_model_round_trip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = export_torch_model(
                AddModule().eval(),
                (torch.ones(2, 3), torch.ones(2, 3)),
                Path(temp_dir) / "add.onnx",
                input_names=["x", "y"],
                output_names=["out"],
            )

            self.assertIn("Add", onnx_node_types(model_path))
            output = run_ort(
                model_path,
                {
                    "x": np.ones((2, 3), dtype=np.float32),
                    "y": np.ones((2, 3), dtype=np.float32),
                },
            )
            np.testing.assert_allclose(output[0], 2.0)


if __name__ == "__main__":
    unittest.main()
