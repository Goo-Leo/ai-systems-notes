from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

FIGURE_NAMES = {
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


def _save(fig: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _elementwise(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axis("off")
    rows = [
        ("X", "[2, 3, 4]", [0, 1, 2]),
        ("bias", "[      4]", [2]),
        ("output", "[2, 3, 4]", [0, 1, 2]),
    ]
    for row, (name, shape, active) in enumerate(rows):
        y = 2 - row
        ax.text(0.02, y, name, fontsize=13, va="center")
        ax.text(0.2, y, shape, family="monospace", fontsize=15, va="center")
        for column in range(3):
            color = "#74c476" if column in active else "#eeeeee"
            ax.add_patch(plt.Rectangle((0.55 + column * 0.13, y - 0.18), 0.1, 0.36, color=color))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 2.5)
    ax.set_title("Broadcasting Aligns Dimensions from the Right")
    _save(fig, output_dir, FIGURE_NAMES["elementwise-broadcasting"][0])

    labels = ["(2,3,4)", "(4,)", "(3,1)", "(2,3)", "(5,)"]
    compatible = np.zeros((len(labels), len(labels)))
    shapes = [(2, 3, 4), (4,), (3, 1), (2, 3), (5,)]
    for row, left in enumerate(shapes):
        for column, right in enumerate(shapes):
            try:
                np.broadcast_shapes(left, right)
                compatible[row, column] = 1
            except ValueError:
                compatible[row, column] = 0
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(compatible, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Broadcast Compatibility")
    fig.colorbar(image, ax=ax, ticks=[0, 1], label="invalid / valid")
    _save(fig, output_dir, FIGURE_NAMES["elementwise-broadcasting"][1])

    x = np.linspace(-3, 3, 200)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, x, label="true branch: x", color="#3182bd")
    ax.plot(x, np.zeros_like(x), label="false branch: 0", color="#969696")
    ax.plot(x, np.where(x > 0, x, 0), label="Where(x > 0)", color="#e6550d", linewidth=3)
    ax.axvline(0, color="black", linestyle="--")
    ax.legend()
    ax.set_title("Where Selects Element by Element")
    _save(fig, output_dir, FIGURE_NAMES["elementwise-broadcasting"][2])


def _reduction(output_dir: Path) -> None:
    matrix = np.arange(12).reshape(3, 4)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(matrix, cmap="Blues")
    for row in range(3):
        for column in range(4):
            axes[0].text(column, row, matrix[row, column], ha="center", va="center")
    axes[0].set_title("Input [3, 4]")
    axes[1].bar(range(3), matrix.sum(axis=1), color="#74c476")
    axes[1].set_title("ReduceSum axis=1 -> [3]")
    axes[1].set_xlabel("row")
    _save(fig, output_dir, FIGURE_NAMES["reduction-operators"][0])

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.axis("off")
    items = [("[2, 3, 4]", 0.05), ("keepdims=False\n[2, 4]", 0.42), ("keepdims=True\n[2, 1, 4]", 0.75)]
    for text, x in items:
        ax.add_patch(plt.Rectangle((x, 0.3), 0.2, 0.4, color="#9ecae1"))
        ax.text(x + 0.1, 0.5, text, ha="center", va="center", fontsize=12)
    ax.annotate("", xy=(0.42, 0.5), xytext=(0.25, 0.5), arrowprops={"arrowstyle": "->"})
    ax.annotate("", xy=(0.75, 0.5), xytext=(0.25, 0.5), arrowprops={"arrowstyle": "->"})
    ax.set_title("keepdims Controls Whether Reduced Axes Remain")
    _save(fig, output_dir, FIGURE_NAMES["reduction-operators"][1])

    lengths = np.logspace(1, 5, 20).astype(int)
    fp16_error = []
    fp32_error = []
    for length in lengths:
        values = np.full(length, 0.1, dtype=np.float16)
        expected = length * 0.1
        fp16_error.append(abs(float(values.sum(dtype=np.float16)) - expected))
        fp32_error.append(abs(float(values.sum(dtype=np.float32)) - expected))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.loglog(lengths, fp16_error, marker="o", label="FP16 accumulator")
    ax.loglog(lengths, fp32_error, marker="o", label="FP32 accumulator")
    ax.set_xlabel("number of terms")
    ax.set_ylabel("absolute error")
    ax.set_title("Accumulator Precision Changes Reduction Error")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["reduction-operators"][2])


def _indexing(output_dir: Path) -> None:
    source = np.arange(8).reshape(2, 4)
    indices = np.array([[0, 2], [1, 3]])
    gathered = np.take_along_axis(source, indices, axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, data, title in zip(axes, (source, indices, gathered), ("Source", "Gather indices", "Output")):
        ax.imshow(data, cmap="Blues")
        for row in range(data.shape[0]):
            for column in range(data.shape[1]):
                ax.text(column, row, data[row, column], ha="center", va="center")
        ax.set_title(title)
    _save(fig, output_dir, FIGURE_NAMES["indexing-composition"][0])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["first write", "second write", "final slot"], [3, 7, 7], color=["#9ecae1", "#fdae6b", "#74c476"])
    ax.set_ylabel("value")
    ax.set_title("Duplicate Scatter Indices Need a Defined Policy")
    _save(fig, output_dir, FIGURE_NAMES["indexing-composition"][1])

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.axis("off")
    stages = [("Slice", "[2,2]"), ("Concat", "[2,4]"), ("Split", "2 x [2,2]"), ("Pad", "[2,4]"), ("Expand", "[2,3]")]
    for index, (name, shape) in enumerate(stages):
        x = 0.02 + index * 0.195
        ax.add_patch(plt.Rectangle((x, 0.35), 0.16, 0.3, color="#9ecae1"))
        ax.text(x + 0.08, 0.5, f"{name}\n{shape}", ha="center", va="center")
        if index:
            ax.annotate("", xy=(x, 0.5), xytext=(x - 0.035, 0.5), arrowprops={"arrowstyle": "->"})
    ax.set_title("Composition Operators Transform Shape and Data Placement")
    _save(fig, output_dir, FIGURE_NAMES["indexing-composition"][2])


def _loss(output_dir: Path) -> None:
    magnitudes = np.linspace(1, 1000, 200)
    stable = np.log1p(np.exp(-np.minimum(magnitudes, 700)))
    with np.errstate(over="ignore", invalid="ignore"):
        naive = -np.log(np.exp(magnitudes) / (np.exp(magnitudes) + 1))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(magnitudes, stable, label="stable")
    ax.plot(magnitudes, naive, label="naive", linestyle="--")
    ax.set_title("Stable Cross Entropy Avoids Overflow")
    ax.set_xlabel("logit magnitude")
    ax.set_ylabel("loss")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["loss-functions"][0])

    logits = np.linspace(-10, 10, 300)
    loss_positive = np.logaddexp(0, -logits)
    loss_negative = np.logaddexp(0, logits)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(logits, loss_positive, label="target = 1")
    ax.plot(logits, loss_negative, label="target = 0")
    ax.set_title("BCEWithLogits Loss")
    ax.set_xlabel("logit")
    ax.set_ylabel("loss")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["loss-functions"][1])

    prediction = np.linspace(-2, 2, 300)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(prediction, 2 * prediction, label="MSE gradient")
    ax.plot(prediction, 1 / (1 + np.exp(-prediction)) - 1, label="BCE gradient, target=1")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Loss Functions Produce Different Gradient Shapes")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["loss-functions"][2])


def _vision(output_dir: Path) -> None:
    boxes = [
        (0, 0, 2, 2, "#31a354", "keep"),
        (0.2, 0.2, 2, 2, "#de2d26", "suppress"),
        (3, 3, 2, 2, "#3182bd", "_nolegend_"),
    ]
    fig, ax = plt.subplots(figsize=(6, 6))
    for x, y, width, height, color, label in boxes:
        ax.add_patch(plt.Rectangle((x, y), width, height, fill=False, linewidth=3, edgecolor=color, label=label))
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-0.5, 5.5)
    ax.set_aspect("equal")
    ax.set_title("NMS Keeps High Scores and Suppresses Overlap")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["detection-vision-operators"][0])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.arange(16).reshape(4, 4), cmap="Blues", origin="lower")
    ax.add_patch(plt.Rectangle((0.4, 0.5), 2.2, 2.0, fill=False, edgecolor="#de2d26", linewidth=3))
    for x in np.linspace(0.95, 2.05, 2):
        for y in np.linspace(1.0, 2.0, 2):
            ax.plot(x, y, "o", color="#31a354")
    ax.set_title("ROIAlign Samples Continuous Coordinates")
    _save(fig, output_dir, FIGURE_NAMES["detection-vision-operators"][1])

    output_index = np.arange(5)
    half_pixel = (output_index + 0.5) * 4 / 5 - 0.5
    align_corners = output_index * 3 / 4
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(output_index, half_pixel, marker="o", label="half_pixel")
    ax.plot(output_index, align_corners, marker="o", label="align_corners")
    ax.set_xlabel("output coordinate")
    ax.set_ylabel("source coordinate")
    ax.set_title("Resize Coordinate Transformation Modes")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["detection-vision-operators"][2])


def _precision(output_dir: Path) -> None:
    names = ["FP16", "BF16", "FP32"]
    max_exp10 = [np.log10(np.finfo(np.float16).max), 38.5, np.log10(np.finfo(np.float32).max)]
    min_exp10 = [np.log10(np.finfo(np.float16).tiny), -38.0, np.log10(np.finfo(np.float32).tiny)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, max_exp10, color="#74c476", label="log10 max")
    ax.bar(names, min_exp10, color="#9ecae1", label="log10 tiny")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Floating-Point Dynamic Range")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["numeric-precision"][0])

    magnitudes = np.logspace(-3, 3, 200)
    spacing16 = np.spacing(magnitudes.astype(np.float16)).astype(np.float32)
    spacing32 = np.spacing(magnitudes.astype(np.float32))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.loglog(magnitudes, np.abs(spacing16), label="FP16 spacing")
    ax.loglog(magnitudes, np.abs(spacing32), label="FP32 spacing")
    ax.set_title("Representable Spacing Grows with Magnitude")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["numeric-precision"][1])

    lengths = np.logspace(1, 5, 20).astype(int)
    errors = {"FP16": [], "FP32 accumulator": []}
    for length in lengths:
        values = np.full(length, 0.1, dtype=np.float16)
        expected = length * 0.1
        errors["FP16"].append(abs(float(values.sum(dtype=np.float16)) - expected))
        errors["FP32 accumulator"].append(abs(float(values.sum(dtype=np.float32)) - expected))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, error in errors.items():
        ax.loglog(lengths, error, marker="o", label=name)
    ax.set_title("Accumulation Error")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["numeric-precision"][2])


def _ptq(output_dir: Path) -> None:
    x = np.linspace(-2, 2, 300)
    scale = 0.25
    q = np.clip(np.round(x / scale), -8, 7)
    dq = q * scale
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, x, label="float", color="#969696")
    ax.step(x, dq, label="QDQ", color="#de2d26")
    ax.set_title("Quantize -> Integer Grid -> Dequantize")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["quantization-qdq-ptq"][0])

    rng = np.random.default_rng(42)
    calibration = rng.normal(size=5000)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(calibration, bins=60, color="#9ecae1")
    bound = np.quantile(np.abs(calibration), 0.995)
    ax.axvline(-bound, color="#de2d26", linestyle="--")
    ax.axvline(bound, color="#de2d26", linestyle="--", label="calibration range")
    ax.set_title("Calibration Chooses an Activation Range")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["quantization-qdq-ptq"][1])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(["FP32", "dynamic", "static QDQ"], [100, 38, 45], color=["#9ecae1", "#74c476", "#fdae6b"])
    axes[0].set_title("Illustrative Model Size")
    axes[0].set_ylabel("relative bytes")
    axes[1].bar(["FP32", "dynamic", "static QDQ"], [0, 0.018, 0.012], color=["#9ecae1", "#74c476", "#fdae6b"])
    axes[1].set_title("Illustrative Output Error")
    _save(fig, output_dir, FIGURE_NAMES["quantization-qdq-ptq"][2])


def _qat(output_dir: Path) -> None:
    x = np.linspace(-1, 1, 300)
    scale = 0.125
    fake = np.round(x / scale) * scale
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, x, label="identity")
    ax.step(x, fake, label="FakeQuant")
    ax.set_title("FakeQuant Forward Pass Is a Staircase")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["quantization-qat"][0])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, np.zeros_like(x), label="true round gradient")
    ax.plot(x, np.ones_like(x), label="STE gradient")
    ax.set_title("STE Replaces the Zero Round Gradient")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["quantization-qat"][1])

    steps = np.arange(30)
    ptq = np.full_like(steps, 0.22, dtype=float)
    qat = 0.8 * np.exp(-steps / 7) + 0.08
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, ptq, label="post-training quantization error")
    ax.plot(steps, qat, label="QAT training loss")
    ax.set_title("QAT Adapts Parameters to Quantization Noise")
    ax.set_xlabel("training step")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["quantization-qat"][2])


def _transformer(output_dir: Path) -> None:
    angle = np.pi / 3
    original = np.array([1.0, 0.3])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = rotation @ original
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.quiver(0, 0, original[0], original[1], angles="xy", scale_units="xy", scale=1, label="original")
    ax.quiver(0, 0, rotated[0], rotated[1], angles="xy", scale_units="xy", scale=1, color="#de2d26", label="RoPE")
    circle = plt.Circle((0, 0), np.linalg.norm(original), fill=False, linestyle="--")
    ax.add_patch(circle)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.set_title("RoPE Rotates Pairs and Preserves Norm")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["transformer-core-operators"][0])

    sequence = np.arange(1, 129)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, heads in (("MHA", 8), ("GQA", 2), ("MQA", 1)):
        ax.plot(sequence, sequence * heads * 2 * 64 * 2 / 1024, label=name)
    ax.set_xlabel("sequence length")
    ax.set_ylabel("KV cache KiB")
    ax.set_title("KV Cache Grows with Sequence and KV Heads")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["transformer-core-operators"][1])

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (name, kv_heads) in zip(axes, (("MHA", 8), ("GQA", 2), ("MQA", 1))):
        for q_head in range(8):
            target = q_head * kv_heads // 8
            ax.plot([0, 1], [q_head, target], color="#3182bd")
        ax.scatter(np.zeros(8), np.arange(8), color="#74c476", label="Q heads")
        ax.scatter(np.ones(kv_heads), np.arange(kv_heads), color="#de2d26", label="KV heads")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle("GQA and MQA Share K/V Heads")
    _save(fig, output_dir, FIGURE_NAMES["transformer-core-operators"][2])


def _efficient_attention(output_dir: Path) -> None:
    sequence = np.array([128, 256, 512, 1024, 2048])
    standard = sequence ** 2 * 4 / 1024 ** 2
    blockwise = sequence * 128 * 4 / 1024 ** 2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sequence, standard, marker="o", label="full score matrix")
    ax.plot(sequence, blockwise, marker="o", label="128-key block")
    ax.set_xlabel("sequence length")
    ax.set_ylabel("intermediate MiB")
    ax.set_title("Blockwise Attention Reduces Intermediate Memory")
    ax.legend()
    _save(fig, output_dir, FIGURE_NAMES["efficient-attention"][0])

    scores = np.array([2.0, 1.0, 4.0, 3.0, 0.0, 5.0])
    running_max = np.maximum.accumulate(scores)
    running_sum = []
    total = 0.0
    previous_max = -np.inf
    for score, current_max in zip(scores, running_max):
        total = np.exp(previous_max - current_max) * total + np.exp(score - current_max)
        running_sum.append(total)
        previous_max = current_max
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].step(range(len(scores)), running_max, where="mid", label="running max")
    axes[0].plot(scores, "o", label="score")
    axes[0].legend()
    axes[1].step(range(len(scores)), running_sum, where="mid", color="#de2d26", label="renormalized sum")
    axes[1].legend()
    axes[1].set_xlabel("processed element")
    fig.suptitle("Online Softmax Updates Stable Statistics")
    _save(fig, output_dir, FIGURE_NAMES["efficient-attention"][1])

    matrix = np.zeros((8, 8))
    matrix[:, :2] = 1
    matrix[:, 2:4] = 2
    matrix[:, 4:6] = 3
    matrix[:, 6:8] = 4
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    for boundary in (1.5, 3.5, 5.5):
        ax.axvline(boundary, color="white", linewidth=3)
    ax.set_xlabel("K/V blocks")
    ax.set_ylabel("Q rows")
    ax.set_title("Blockwise Attention Streams K/V Tiles")
    fig.colorbar(image, ax=ax, label="processing order")
    _save(fig, output_dir, FIGURE_NAMES["efficient-attention"][2])


GENERATORS: dict[str, Callable[[Path], None]] = {
    "elementwise-broadcasting": _elementwise,
    "reduction-operators": _reduction,
    "indexing-composition": _indexing,
    "loss-functions": _loss,
    "detection-vision-operators": _vision,
    "numeric-precision": _precision,
    "quantization-qdq-ptq": _ptq,
    "quantization-qat": _qat,
    "transformer-core-operators": _transformer,
    "efficient-attention": _efficient_attention,
}


def generate_topic(slug: str, output_dir: str | Path) -> None:
    try:
        generator = GENERATORS[slug]
    except KeyError as exc:
        raise ValueError(f"unknown figure topic: {slug}") from exc
    generator(Path(output_dir))
