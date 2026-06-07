# Operator Content Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add ten runnable operator experiment notebooks covering the approved basic, vision, precision, quantization, and Transformer topics, with reproducible figures and CPU-first verification.

**Architecture:** A shared experiment module owns ONNX export, ORT execution, comparisons, timing, and capability checks. A tested notebook builder stores structured Markdown/code cells and generates consistent `.ipynb` files. Each topic keeps an independent figure script and image directory; a repository validator checks notebook structure and links before `nbclient` executes every core notebook.

**Tech Stack:** Python 3.12, NumPy, Matplotlib, PyTorch, ONNX, ONNX Runtime, ONNX Script, nbformat, nbclient, pytest.

---

## File Map

**Create shared infrastructure**

- `机器学习/算子/_shared/__init__.py`
- `机器学习/算子/_shared/operator_experiments.py`
- `scripts/build_operator_notebooks.py`
- `scripts/validate_operator_notebooks.py`
- `tests/test_operator_experiments.py`
- `tests/test_operator_notebook_builder.py`
- `requirements-operators.txt`
- `.gitignore`

**Create navigation**

- `机器学习/算子/README.md`

**Create topic artifacts**

- `机器学习/算子/基础与广播算子/elementwise-broadcasting.ipynb`
- `机器学习/算子/基础与广播算子/scripts/generate_elementwise_broadcasting_figures.py`
- `机器学习/算子/基础与广播算子/images/elementwise-broadcasting/*.png`
- `机器学习/算子/Reduce算子/reduction-operators.ipynb`
- `机器学习/算子/Reduce算子/scripts/generate_reduction_figures.py`
- `机器学习/算子/Reduce算子/images/reduction-operators/*.png`
- `机器学习/算子/索引与组合算子/indexing-composition.ipynb`
- `机器学习/算子/索引与组合算子/scripts/generate_indexing_composition_figures.py`
- `机器学习/算子/索引与组合算子/images/indexing-composition/*.png`
- `机器学习/算子/损失函数/loss-functions.ipynb`
- `机器学习/算子/损失函数/scripts/generate_loss_function_figures.py`
- `机器学习/算子/损失函数/images/loss-functions/*.png`
- `机器学习/算子/检测与视觉算子/detection-vision-operators.ipynb`
- `机器学习/算子/检测与视觉算子/scripts/generate_detection_vision_figures.py`
- `机器学习/算子/检测与视觉算子/images/detection-vision-operators/*.png`
- `机器学习/算子/数值精度/numeric-precision.ipynb`
- `机器学习/算子/数值精度/scripts/generate_numeric_precision_figures.py`
- `机器学习/算子/数值精度/images/numeric-precision/*.png`
- `机器学习/算子/量化算子/quantization-qdq-ptq.ipynb`
- `机器学习/算子/量化算子/scripts/generate_quantization_ptq_figures.py`
- `机器学习/算子/量化算子/images/quantization-qdq-ptq/*.png`
- `机器学习/算子/量化训练/quantization-qat.ipynb`
- `机器学习/算子/量化训练/scripts/generate_quantization_qat_figures.py`
- `机器学习/算子/量化训练/images/quantization-qat/*.png`
- `机器学习/算子/Transformer核心算子/transformer-core-operators.ipynb`
- `机器学习/算子/Transformer核心算子/scripts/generate_transformer_core_figures.py`
- `机器学习/算子/Transformer核心算子/images/transformer-core-operators/*.png`
- `机器学习/算子/高效注意力/efficient-attention.ipynb`
- `机器学习/算子/高效注意力/scripts/generate_efficient_attention_figures.py`
- `机器学习/算子/高效注意力/images/efficient-attention/*.png`

## Task 1: Shared Experiment Utilities

**Files:**
- Create: `tests/test_operator_experiments.py`
- Create: `机器学习/算子/_shared/__init__.py`
- Create: `机器学习/算子/_shared/operator_experiments.py`

- [ ] **Step 1: Write failing utility tests**

Cover deterministic seeding, error statistics, node extraction, CPU timing, optional capability reporting, temporary artifact paths, and a minimal `Add` model round trip.

```python
def test_compare_outputs_reports_small_error():
    stats = compare_outputs(
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([1.0, 2.000001], dtype=np.float32),
    )
    assert stats["max_abs_error"] < 2e-6


def test_benchmark_returns_positive_milliseconds():
    result = benchmark(lambda: np.arange(16).sum(), warmup=1, iterations=3)
    assert result["mean_ms"] > 0
    assert result["iterations"] == 3


def test_add_model_round_trip(tmp_path):
    model_path = export_torch_model(
        AddModule(),
        (torch.ones(2, 3), torch.ones(2, 3)),
        tmp_path / "add.onnx",
        input_names=["x", "y"],
        output_names=["out"],
    )
    assert "Add" in onnx_node_types(model_path)
    output = run_ort(model_path, {"x": np.ones((2, 3), np.float32), "y": np.ones((2, 3), np.float32)})
    np.testing.assert_allclose(output[0], 2.0)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```powershell
python -m pytest tests/test_operator_experiments.py -v
```

Expected: import failure because `_shared/operator_experiments.py` does not exist.

- [ ] **Step 3: Implement minimal shared utilities**

Implement these public functions:

```python
set_seed(seed: int = 42) -> None
capabilities() -> dict[str, object]
artifact_path(name: str) -> pathlib.Path
compare_outputs(reference, actual) -> dict[str, float]
benchmark(fn, warmup: int = 5, iterations: int = 20) -> dict[str, float]
export_torch_model(model, args, output_path, *, input_names, output_names, opset_version=18, dynamic_shapes=None) -> pathlib.Path
onnx_node_types(model_path) -> list[str]
run_ort(model_path, feeds) -> list[np.ndarray]
```

`export_torch_model` first attempts `dynamo=True`; if the installed exporter cannot complete, it retries the legacy exporter and reports which path was used.

- [ ] **Step 4: Run tests and verify GREEN**

Run:

```powershell
python -m pytest tests/test_operator_experiments.py -v
```

Expected: all utility tests pass.

## Task 2: Notebook Builder and Structural Validator

**Files:**
- Create: `tests/test_operator_notebook_builder.py`
- Create: `scripts/build_operator_notebooks.py`
- Create: `scripts/validate_operator_notebooks.py`

- [ ] **Step 1: Write failing manifest and structure tests**

```python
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


def test_manifest_has_all_approved_topics():
    assert set(TOPICS) == EXPECTED_SLUGS


def test_every_topic_has_markdown_code_and_required_sections():
    for topic in TOPICS.values():
        notebook = build_notebook(topic)
        cell_types = {cell.cell_type for cell in notebook.cells}
        assert cell_types == {"markdown", "code"}
        text = "\n".join("".join(cell.source) for cell in notebook.cells)
        for heading in ("学习目标", "NumPy", "PyTorch", "ONNX", "部署注意点", "实验结论"):
            assert heading in text
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```powershell
python -m pytest tests/test_operator_notebook_builder.py -v
```

Expected: import failure because the builder does not exist.

- [ ] **Step 3: Implement builder primitives and empty topic manifest**

Use `nbformat.v4.new_notebook`, `new_markdown_cell`, and `new_code_cell`. Every generated notebook receives:

```python
metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
```

Define a `Topic` dataclass with `slug`, `directory`, `filename`, and `cells`. Define shared setup and capability cells once, then compose topic-specific cells.

- [ ] **Step 4: Add validator behavior**

The validator must return nonzero when:

- notebook JSON is invalid;
- a new notebook lacks Markdown or code cells;
- a relative Markdown image/link target is missing;
- a cell output contains more than 200 KB;
- `_shared.operator_experiments` cannot import.

- [ ] **Step 5: Run builder tests and verify GREEN**

Run:

```powershell
python -m pytest tests/test_operator_notebook_builder.py -v
```

Expected: tests pass with manifest placeholders represented by valid cells.

## Task 3: Environment and Navigation

**Files:**
- Create: `requirements-operators.txt`
- Modify or create: `.gitignore`
- Create: `机器学习/算子/README.md`

- [ ] **Step 1: Add dependency contract**

Declare compatible lower bounds without patch-level pinning:

```text
numpy>=2.0
matplotlib>=3.8
torch>=2.6
torchvision>=0.21
onnx>=1.17
onnxruntime>=1.20
onnxscript>=0.3
nbformat>=5.10
nbclient>=0.10
pytest>=8.0
```

- [ ] **Step 2: Ignore generated runtime artifacts**

Add only missing entries:

```gitignore
.artifacts/
__pycache__/
.pytest_cache/
.ipynb_checkpoints/
```

- [ ] **Step 3: Write operator index**

Document prerequisites, CPU-first execution, optional hardware behavior, existing topics, the ten new topics, and recommended order:

1. elementwise and broadcasting;
2. reduction;
3. indexing/composition;
4. loss functions;
5. vision;
6. precision;
7. PTQ;
8. QAT;
9. Transformer core;
10. efficient attention.

- [ ] **Step 4: Verify links**

Run:

```powershell
python scripts/validate_operator_notebooks.py --links-only
```

Expected: existing links pass; links to not-yet-generated notebooks are not added until their task completes.

## Task 4: Elementwise/Broadcasting and Reduction Topics

**Files:**
- Modify: `scripts/build_operator_notebooks.py`
- Create: `机器学习/算子/基础与广播算子/scripts/generate_elementwise_broadcasting_figures.py`
- Create: `机器学习/算子/Reduce算子/scripts/generate_reduction_figures.py`
- Generate the two notebooks and six or more PNG files.

- [ ] **Step 1: Extend failing topic-content tests**

Assert code sources contain:

```python
assert "np.broadcast_shapes" in elementwise_source
assert "class ElementwiseModule" in elementwise_source
assert "ReduceSum" in reduction_source
assert "keepdims" in reduction_source
assert "float16" in reduction_source
```

- [ ] **Step 2: Run focused tests and verify RED**

```powershell
python -m pytest tests/test_operator_notebook_builder.py -k "elementwise or reduction" -v
```

- [ ] **Step 3: Implement notebook experiments**

Elementwise cells:

- implement `broadcastable`;
- compare NumPy and PyTorch Add/Mul/Div/Pow/Clip/Where;
- catch an incompatible-shape error;
- export a module returning representative elementwise outputs;
- inspect `Add`, `Mul`, `Div`, `Pow`, `Clip`, and `Where`;
- run ORT and compare outputs;
- benchmark broadcast bias addition.

Reduction cells:

- implement reference sum/mean/max;
- demonstrate positive and negative axes;
- compare `keepdims=True/False`;
- compare FP16 accumulation with FP32 accumulation;
- export Sum/Mean/Max/ArgMax;
- run ORT and compare outputs;
- explain discrete ArgMax gradients.

- [ ] **Step 4: Implement figure scripts**

Generate:

- `broadcast-axis-alignment.png`
- `broadcast-valid-invalid.png`
- `where-selection-flow.png`
- `reduction-axis-flow.png`
- `keepdims-shape-change.png`
- `fp16-accumulation-error.png`

- [ ] **Step 5: Build and verify**

```powershell
python scripts/build_operator_notebooks.py --topics elementwise-broadcasting reduction-operators
python 机器学习/算子/基础与广播算子/scripts/generate_elementwise_broadcasting_figures.py
python 机器学习/算子/Reduce算子/scripts/generate_reduction_figures.py
python scripts/validate_operator_notebooks.py --topics elementwise-broadcasting reduction-operators
```

Expected: all commands exit 0.

## Task 5: Indexing/Composition and Loss Topics

**Files:**
- Modify: `scripts/build_operator_notebooks.py`
- Create two figure scripts and generate two notebooks plus six or more images.

- [ ] **Step 1: Add failing content assertions**

```python
assert all(name in indexing_source for name in ("Gather", "Scatter", "Slice", "Concat", "Split", "Pad", "Expand"))
assert all(name in loss_source for name in ("CrossEntropy", "BCE", "MSE", "KLDiv"))
assert "logsumexp" in loss_source
assert "backward()" in loss_source
```

- [ ] **Step 2: Verify RED**

```powershell
python -m pytest tests/test_operator_notebook_builder.py -k "indexing or loss" -v
```

- [ ] **Step 3: Implement indexing notebook**

Use small tensors to demonstrate:

- Gather vs advanced indexing;
- Scatter with unique and duplicate indices;
- Slice with starts/ends/axes/steps;
- Concat and Split shape contracts;
- Pad modes supported by core experiment;
- Expand as a view-like broadcast;
- out-of-range index failures;
- ONNX export and ORT comparison.

- [ ] **Step 4: Implement loss notebook**

Implement stable reference formulas:

```python
def stable_cross_entropy(logits, targets):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return -log_probs[np.arange(targets.size), targets].mean()
```

Compare stable and naive formulas on extreme logits; compare PyTorch losses and gradients; export inference-time loss graphs where supported; directly build ONNX graphs for unsupported training semantics.

- [ ] **Step 5: Add figures and verify**

Generate indexing flow, scatter collision, pad/concat shape, stable CE, BCE saturation, and loss gradient images. Run builder, both figure scripts, validator, and focused tests.

## Task 6: Detection/Vision and Numeric Precision Topics

**Files:**
- Modify: `scripts/build_operator_notebooks.py`
- Create two figure scripts and generated artifacts.

- [ ] **Step 1: Add failing content assertions**

```python
assert all(name in vision_source for name in ("NonMaxSuppression", "RoiAlign", "Resize"))
assert "torchvision" in vision_source and "SKIPPED" in vision_source
assert all(name in precision_source for name in ("FP32", "FP16", "BF16", "INT8"))
assert "catastrophic" in precision_source.lower()
```

- [ ] **Step 2: Verify RED**

Run focused pytest selection.

- [ ] **Step 3: Implement detection/vision experiments**

- NumPy IoU and NMS are the core reference.
- `torchvision.ops` comparison is optional and capability-guarded.
- Build ONNX `NonMaxSuppression`, `RoiAlign`, and `Resize` graphs directly with `onnx.helper`.
- Execute supported CPU graphs in ORT.
- Compare NMS as a set when scores tie.
- Explain Resize coordinate transformation and ROIAlign sampling.

- [ ] **Step 4: Implement precision experiments**

- print `np.finfo` ranges;
- demonstrate overflow, underflow, rounding, cancellation, and accumulation;
- compare PyTorch FP16/BF16/FP32;
- implement affine INT8 quantize/dequantize;
- avoid making BF16 ORT support a hard requirement.

- [ ] **Step 5: Add figures and verify**

Generate NMS suppression steps, ROI sampling, Resize mapping, floating range, rounding spacing, and accumulation error images. Run all focused verification commands.

## Task 7: PTQ and QAT Topics

**Files:**
- Modify: `scripts/build_operator_notebooks.py`
- Create PTQ/QAT figure scripts and generated artifacts.

- [ ] **Step 1: Add failing content assertions**

```python
assert all(name in ptq_source for name in ("quantize_dynamic", "quantize_static", "CalibrationDataReader", "QDQ"))
assert all(name in qat_source for name in ("FakeQuant", "observer", "STE", "QAT"))
assert "SKIPPED" in ptq_source
```

- [ ] **Step 2: Verify RED**

Run focused pytest selection.

- [ ] **Step 3: Implement PTQ notebook**

Use a deterministic small MLP:

- export FP32 ONNX;
- dynamic quantize weights;
- static QDQ quantize with a small calibration reader;
- inspect node types;
- compare size, error, and CPU timing;
- if the installed ORT lacks a quantization feature, print `SKIPPED` only for that branch while retaining direct Q/DQ math experiments.

- [ ] **Step 4: Implement QAT notebook**

Use an explicit fake-quantizer:

```python
class StraightThroughRound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output
```

Train a tiny regression/classification model for a fixed small number of steps, compare PTQ-style and QAT-style fake quantization error, and build a stable Q/DQ ONNX graph for ORT validation.

- [ ] **Step 5: Add figures and verify**

Generate Q/DQ flow, calibration range, model comparison, fake-quant staircase, STE gradient, and PTQ/QAT loss images. Run focused tests, scripts, validator, and both notebooks.

## Task 8: Transformer Core and Efficient Attention Topics

**Files:**
- Modify: `scripts/build_operator_notebooks.py`
- Create Transformer/attention figure scripts and generated artifacts.

- [ ] **Step 1: Add failing content assertions**

```python
assert all(name in transformer_source for name in ("RoPE", "KV Cache", "MQA", "GQA", "SwiGLU"))
assert all(name in efficient_source for name in ("online softmax", "blockwise", "scaled_dot_product_attention"))
assert "SKIPPED" in efficient_source
```

- [ ] **Step 2: Verify RED**

Run focused pytest selection.

- [ ] **Step 3: Implement Transformer core notebook**

- RoPE reference with norm-preservation assertion.
- Full causal attention and token-by-token cached decoding with final-token equality assertion.
- MHA/MQA/GQA shape and cache byte comparison.
- SwiGLU NumPy/PyTorch comparison and ONNX export.
- ORT run for the SwiGLU/core tensor graph.

- [ ] **Step 4: Implement efficient attention notebook**

Implement:

```python
def online_softmax_update(m_prev, l_prev, block_scores):
    m_block = block_scores.max(dim=-1).values
    m_new = torch.maximum(m_prev, m_block)
    alpha = torch.exp(m_prev - m_new)
    block_exp = torch.exp(block_scores - m_new.unsqueeze(-1))
    l_new = alpha * l_prev + block_exp.sum(dim=-1)
    return m_new, l_new, block_exp, alpha
```

Build a CPU teaching implementation of blockwise attention, compare with standard attention, estimate intermediate memory, and conditionally benchmark fused SDPA on CUDA.

- [ ] **Step 5: Add figures and verify**

Generate RoPE rotation, cache growth, GQA head sharing, attention matrix memory, online softmax, and blockwise flow images. Run focused verification.

## Task 9: Full Notebook Execution

**Files:**
- Modify any new files only when failures identify a real defect.

- [ ] **Step 1: Install missing dependencies**

Run:

```powershell
python -m pip install -r requirements-operators.txt
```

Expected: ONNX, ONNX Runtime, ONNX Script, torchvision, and pytest import successfully.

- [ ] **Step 2: Run all unit tests**

```powershell
python -m pytest tests -v
```

Expected: all tests pass.

- [ ] **Step 3: Rebuild all notebooks and figures**

```powershell
python scripts/build_operator_notebooks.py
Get-ChildItem '机器学习/算子' -Recurse -Filter 'generate_*_figures.py' | ForEach-Object { python $_.FullName }
```

Expected: every script exits 0 and images are regenerated.

- [ ] **Step 4: Validate all artifacts**

```powershell
python scripts/validate_operator_notebooks.py
```

Expected: ten new notebooks valid, local links present, outputs within size limit.

- [ ] **Step 5: Execute notebooks on CPU**

Add an execution mode to the validator or builder runner:

```powershell
python scripts/validate_operator_notebooks.py --execute --timeout 300
```

Expected: all ten notebooks execute successfully; unsupported optional hardware branches print `SKIPPED`.

- [ ] **Step 6: Inspect repository changes**

```powershell
git diff --check
git status --short
```

Expected: no whitespace errors and no user-owned pre-existing changes reverted.

## Task 10: Final Review and Documentation Consistency

**Files:**
- Modify: `机器学习/算子/README.md`
- Modify new notebooks/scripts only if review finds defects.

- [ ] **Step 1: Check approved scope line by line**

Confirm every topic, experiment layer, CPU requirement, optional hardware behavior, and image requirement from the design document has an implementation.

- [ ] **Step 2: Run fresh final verification**

```powershell
python -m pytest tests -v
python scripts/validate_operator_notebooks.py --execute --timeout 300
git diff --check
```

Expected: zero failures and zero diff-check errors.

- [ ] **Step 3: Request code review**

Use `superpowers:requesting-code-review` against the final diff, address any high-confidence findings, and repeat final verification.
