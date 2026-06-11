import unittest

from scripts.build_operator_notebooks import TOPICS, build_notebook


EXPECTED_SLUGS = {
    "elementwise-broadcasting",
    "reduction-operators",
    "indexing-composition",
    "loss-functions",
    "detection-vision-operators",
    "numeric-precision",
    "quantization-qdq-ptq",
    "quantization-qat",
    "transformer-core-operators",
    "efficient-attention",
}

REQUIRED_TERMS = {
    "elementwise-broadcasting": ("np.broadcast_shapes", "ElementwiseModule", "Where"),
    "reduction-operators": ("ReduceSum", "keepdims", "float16"),
    "indexing-composition": ("Gather", "Scatter", "Expand"),
    "loss-functions": ("CrossEntropy", "BCE", "KLDiv", "logsumexp", "backward"),
    "detection-vision-operators": ("NonMaxSuppression", "RoiAlign", "Resize", "SKIPPED"),
    "numeric-precision": ("FP32", "FP16", "BF16", "INT8", "catastrophic"),
    "quantization-qdq-ptq": (
        "quantize_dynamic",
        "quantize_static",
        "CalibrationDataReader",
        "QDQ",
        "onnx.load(fp32_path)",
    ),
    "quantization-qat": ("FakeQuant", "observer", "STE", "QAT"),
    "transformer-core-operators": ("RoPE", "KV Cache", "MQA", "GQA", "SwiGLU"),
    "efficient-attention": (
        "online softmax",
        "blockwise",
        "scaled_dot_product_attention",
        "SKIPPED",
    ),
}


class OperatorNotebookBuilderTests(unittest.TestCase):
    def test_manifest_has_all_approved_topics(self):
        self.assertEqual(set(TOPICS), EXPECTED_SLUGS)

    def test_every_topic_has_markdown_code_and_required_sections(self):
        for topic in TOPICS.values():
            with self.subTest(topic=topic.slug):
                notebook = build_notebook(topic)
                cell_types = {cell.cell_type for cell in notebook.cells}
                self.assertEqual(cell_types, {"markdown", "code"})
                text = "\n".join(str(cell.source) for cell in notebook.cells)
                for heading in (
                    "学习目标",
                    "NumPy",
                    "PyTorch",
                    "ONNX",
                    "部署注意点",
                    "实验结论",
                ):
                    self.assertIn(heading, text)
                for index, cell in enumerate(notebook.cells):
                    self.assertEqual(cell.id, f"{topic.slug}-{index:02d}")

    def test_topic_cells_contain_required_experiments(self):
        for slug, terms in REQUIRED_TERMS.items():
            with self.subTest(topic=slug):
                notebook = build_notebook(TOPICS[slug])
                text = "\n".join(str(cell.source) for cell in notebook.cells)
                for term in terms:
                    self.assertIn(term, text)

    def test_every_experiment_has_purpose_observations_and_interpretation(self):
        for topic in TOPICS.values():
            notebook = build_notebook(topic)
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type != "code" or index == 1:
                    continue

                with self.subTest(topic=topic.slug, cell=index):
                    narrative = str(notebook.cells[index - 1].source)
                    for label in ("**实验目的**", "**观察重点**", "**结果解读**"):
                        self.assertIn(label, narrative)
                    self.assertGreater(len(narrative), 180)


if __name__ == "__main__":
    unittest.main()
