import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OPERATOR_ROOT = ROOT / "机器学习" / "算子"
EXPECTED_NAMES = {
    "elementwise-broadcasting": (
        "broadcast-axis-alignment.png",
        "broadcast-valid-invalid.png",
        "where-selection-flow.png",
    ),
    "reduction-operators": (
        "reduction-axis-flow.png",
        "keepdims-shape-change.png",
        "fp16-accumulation-error.png",
    ),
    "indexing-composition": (
        "gather-scatter-flow.png",
        "scatter-collision.png",
        "composition-shapes.png",
    ),
    "loss-functions": (
        "stable-cross-entropy.png",
        "bce-saturation.png",
        "loss-gradients.png",
    ),
    "detection-vision-operators": (
        "nms-suppression-steps.png",
        "roi-align-sampling.png",
        "resize-coordinate-mapping.png",
    ),
    "numeric-precision": (
        "floating-point-range.png",
        "rounding-spacing.png",
        "accumulation-error.png",
    ),
    "quantization-qdq-ptq": (
        "qdq-flow.png",
        "calibration-range.png",
        "ptq-model-comparison.png",
    ),
    "quantization-qat": (
        "fake-quant-staircase.png",
        "ste-gradient.png",
        "ptq-qat-loss.png",
    ),
    "transformer-core-operators": (
        "rope-rotation.png",
        "kv-cache-growth.png",
        "gqa-head-sharing.png",
    ),
    "efficient-attention": (
        "attention-memory.png",
        "online-softmax.png",
        "blockwise-attention-flow.png",
    ),
}


class OperatorFigureTests(unittest.TestCase):
    def test_every_topic_declares_three_figures(self):
        self.assertEqual(len(EXPECTED_NAMES), 10)
        for slug, names in EXPECTED_NAMES.items():
            with self.subTest(topic=slug):
                self.assertEqual(len(names), 3)
                self.assertEqual(len(set(names)), 3)

    def test_every_topic_generates_nonempty_png_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            program = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(OPERATOR_ROOT)!r})
from _shared.operator_figures import FIGURE_NAMES, generate_topic
root = Path({str(root)!r})
assert FIGURE_NAMES == {EXPECTED_NAMES!r}
for slug in FIGURE_NAMES:
    generate_topic(slug, root / slug)
"""
            result = subprocess.run(
                [sys.executable, "-c", program],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            for slug, names in EXPECTED_NAMES.items():
                with self.subTest(topic=slug):
                    output = root / slug
                    for name in names:
                        path = output / name
                        self.assertTrue(path.exists())
                        self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
