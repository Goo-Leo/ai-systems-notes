from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

import nbformat


ROOT = Path(__file__).resolve().parents[1]
OPERATOR_ROOT = ROOT / "机器学习" / "算子"


@dataclass(frozen=True)
class Topic:
    slug: str
    directory: str
    filename: str
    title: str
    cells: tuple[nbformat.NotebookNode, ...]

    @property
    def path(self) -> Path:
        return OPERATOR_ROOT / self.directory / self.filename


def md(source: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(dedent(source).strip() + "\n")


def code(source: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(dedent(source).strip() + "\n")


SETUP_CELL = code(
    """
    from pathlib import Path
    import math
    import sys
    import warnings

    import numpy as np
    import torch
    import torch.nn.functional as F

    cwd = Path.cwd().resolve()
    OPERATOR_ROOT = next(
        path for path in (cwd, *cwd.parents)
        if (path / "_shared" / "operator_experiments.py").exists()
    )
    if str(OPERATOR_ROOT) not in sys.path:
        sys.path.insert(0, str(OPERATOR_ROOT))

    from _shared.operator_experiments import (
        artifact_path,
        benchmark,
        capabilities,
        compare_outputs,
        export_torch_model,
        onnx_node_types,
        run_ort,
        set_seed,
    )

    set_seed(42)
    CAPS = capabilities()
    print(CAPS)
    """
)


def topic_header(title: str, summary: str, images: tuple[str, str, str]) -> nbformat.NotebookNode:
    return md(
        f"""
        # {title}

        ## 学习目标

        {summary}

        本实验按 NumPy 参考实现、PyTorch 对照、ONNX 图检查和 ONNX Runtime CPU
        验证组织。CUDA、TensorRT 或 torchvision 等非必需能力不可用时会明确显示
        `SKIPPED`。

        ![figure 1](images/{images[0]})

        ![figure 2](images/{images[1]})

        ![figure 3](images/{images[2]})
        """
    )


ELEMENTWISE_CELLS = (
    topic_header(
        "基础与广播算子实验：Elementwise、Where 与 Broadcasting",
        "理解 Add、Sub、Mul、Div、Pow、Clip、Where 的逐元素语义，以及尾维对齐的广播规则。",
        (
            "elementwise-broadcasting/broadcast-axis-alignment.png",
            "elementwise-broadcasting/broadcast-valid-invalid.png",
            "elementwise-broadcasting/where-selection-flow.png",
        ),
    ),
    SETUP_CELL,
    md(
        """
        ## NumPy：广播规则与参考计算

        两个 shape 从尾维开始对齐；对应维度相等、其中一个为 1，或维度缺失时才可广播。
        `np.broadcast_shapes` 可以直接验证 shape 合法性。
        """
    ),
    code(
        """
        shapes = [((2, 3, 4), (4,)), ((2, 1, 4), (3, 1)), ((2, 3), (4,))]
        for left, right in shapes:
            try:
                print(left, right, "->", np.broadcast_shapes(left, right))
            except ValueError as exc:
                print(left, right, "-> expected failure:", exc)

        x_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 10
        bias_np = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32)
        numpy_outputs = {
            "Add": x_np + bias_np,
            "Sub": x_np - bias_np,
            "Mul": x_np * bias_np,
            "Div": x_np / bias_np,
            "Pow": x_np ** 2,
            "Clip": np.clip(x_np, 0.4, 1.6),
            "Where": np.where(x_np > 1.0, x_np, 0.0),
        }
        {name: value.shape for name, value in numpy_outputs.items()}
        """
    ),
    md("## PyTorch：数值对照与梯度"),
    code(
        """
        x = torch.tensor(x_np, requires_grad=True)
        bias = torch.tensor(bias_np, requires_grad=True)

        class ElementwiseModule(torch.nn.Module):
            def forward(self, x, bias):
                add = x + bias
                return (
                    add,
                    x - bias,
                    x * bias,
                    x / bias,
                    x.pow(2),
                    torch.clamp(x, 0.4, 1.6),
                    torch.where(x > 1.0, x, torch.zeros_like(x)),
                )

        module = ElementwiseModule().eval()
        torch_outputs = module(x, bias)
        for (name, expected), actual in zip(numpy_outputs.items(), torch_outputs):
            np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-6, atol=1e-6)

        torch_outputs[0].sum().backward()
        print("x.grad shape:", x.grad.shape, "bias.grad:", bias.grad)
        """
    ),
    md("## ONNX：导出节点与 ONNX Runtime 对照"),
    code(
        """
        model_path = export_torch_model(
            module,
            (x.detach(), bias.detach()),
            artifact_path("elementwise/elementwise.onnx"),
            input_names=["x", "bias"],
            output_names=["add", "sub", "mul", "div", "pow", "clip", "where"],
        )
        nodes = onnx_node_types(model_path)
        print(nodes)
        for expected_node in ("Add", "Sub", "Mul", "Div", "Pow", "Clip", "Where"):
            assert expected_node in nodes

        ort_outputs = run_ort(model_path, {"x": x_np, "bias": bias_np})
        for expected, actual in zip(torch_outputs, ort_outputs):
            print(compare_outputs(expected.detach().numpy(), actual))
            np.testing.assert_allclose(expected.detach().numpy(), actual, rtol=1e-5, atol=1e-6)
        """
    ),
    md("## 部署注意点"),
    code(
        """
        timing = benchmark(lambda: x_np + bias_np, warmup=5, iterations=50)
        print("NumPy broadcast Add:", timing)
        print("广播常常不复制输入，但 kernel 仍需按广播 stride 读取；非法 shape 应在模型导出前发现。")
        """
    ),
    md(
        """
        ## 实验结论

        逐元素算子的数学本身简单，部署风险主要来自广播 shape、dtype 提升和不必要的
        layout 转换。Where 的两个候选分支也必须能广播到共同输出 shape。
        """
    ),
)


REDUCTION_CELLS = (
    topic_header(
        "Reduce 算子实验：Sum、Mean、Max 与 ArgMax",
        "观察 axes、负轴和 keepdims 如何改变输出 shape，并比较低精度累加误差。",
        (
            "reduction-operators/reduction-axis-flow.png",
            "reduction-operators/keepdims-shape-change.png",
            "reduction-operators/fp16-accumulation-error.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：axes 与 keepdims"),
    code(
        """
        x_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        print("input:", x_np.shape)
        print("sum axis=1:", x_np.sum(axis=1).shape)
        print("sum axis=1 keepdims:", x_np.sum(axis=1, keepdims=True).shape)
        print("mean axes=(1, 2):", x_np.mean(axis=(1, 2)))
        print("max axis=-1:", x_np.max(axis=-1))
        print("argmax axis=-1:", x_np.argmax(axis=-1))

        values = np.full(10000, 0.1, dtype=np.float16)
        sum_fp16 = values.sum(dtype=np.float16)
        sum_fp32 = values.sum(dtype=np.float32)
        print("float16 accumulation:", sum_fp16, "float32 accumulation:", sum_fp32)
        """
    ),
    md("## PyTorch：Reduce 与离散输出"),
    code(
        """
        x = torch.tensor(x_np)

        class ReductionModule(torch.nn.Module):
            def forward(self, x):
                return (
                    torch.sum(x, dim=1, keepdim=True),
                    torch.mean(x, dim=(1, 2), keepdim=False),
                    torch.amax(x, dim=-1, keepdim=False),
                    torch.argmax(x, dim=-1, keepdim=False),
                )

        module = ReductionModule().eval()
        outputs = module(x)
        for output in outputs:
            print(output.shape, output.dtype)
        print("ArgMax is discrete and has no useful gradient.")
        """
    ),
    md("## ONNX：ReduceSum、ReduceMean、ReduceMax 与 ArgMax"),
    code(
        """
        model_path = export_torch_model(
            module,
            (x,),
            artifact_path("reduction/reductions.onnx"),
            input_names=["x"],
            output_names=["sum", "mean", "max", "argmax"],
        )
        nodes = onnx_node_types(model_path)
        print(nodes)
        for expected_node in ("ReduceSum", "ReduceMean", "ReduceMax", "ArgMax"):
            assert expected_node in nodes

        ort_outputs = run_ort(model_path, {"x": x_np})
        for expected, actual in zip(outputs, ort_outputs):
            np.testing.assert_allclose(expected.numpy(), actual, rtol=1e-5, atol=1e-6)
        """
    ),
    md("## 部署注意点"),
    code(
        """
        print(benchmark(lambda: x_np.sum(axis=(1, 2)), warmup=5, iterations=50))
        print("大维度 Reduce 往往受内存带宽、并行归约顺序和累加 dtype 影响。")
        """
    ),
    md(
        """
        ## 实验结论

        `keepdims` 决定归约轴是否保留为 1，直接影响后续广播。FP16 输入不意味着必须
        用 FP16 累加；高精度 accumulator 常能显著降低误差。
        """
    ),
)


INDEXING_CELLS = (
    topic_header(
        "索引与组合算子实验：Gather、Scatter、Slice、Concat、Split、Pad、Expand",
        "用小张量观察数据搬运、索引冲突和 shape 组合规则。",
        (
            "indexing-composition/gather-scatter-flow.png",
            "indexing-composition/scatter-collision.png",
            "indexing-composition/composition-shapes.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：Gather、Slice、Concat 与 Pad"),
    code(
        """
        x_np = np.arange(8, dtype=np.float32).reshape(2, 4)
        index_np = np.array([[0, 2], [1, 3]], dtype=np.int64)
        gathered_np = np.take_along_axis(x_np, index_np, axis=1)
        sliced_np = x_np[:, 1:3]
        concatenated_np = np.concatenate([sliced_np, sliced_np], axis=1)
        split_np = np.split(concatenated_np, 2, axis=1)
        padded_np = np.pad(split_np[0], ((0, 0), (1, 1)))
        expanded_np = np.broadcast_to(x_np[:, :1], (2, 3))
        print(gathered_np, sliced_np, padded_np, expanded_np, sep="\\n---\\n")

        try:
            np.take_along_axis(x_np, np.array([[9], [0]]), axis=1)
        except IndexError as exc:
            print("expected out-of-range failure:", exc)
        """
    ),
    md("## PyTorch：Scatter 冲突与组合"),
    code(
        """
        x = torch.tensor(x_np)
        index = torch.tensor(index_np)

        class IndexingModule(torch.nn.Module):
            def forward(self, x, index):
                gathered = torch.gather(x, 1, index)
                scattered = torch.zeros_like(x).scatter(1, index, gathered)
                sliced = x[:, 1:3]
                concatenated = torch.cat([sliced, sliced], dim=1)
                left, right = torch.split(concatenated, 2, dim=1)
                padded = F.pad(left, (1, 1))
                expanded = x[:, :1].expand(-1, 3)
                return gathered, scattered, sliced, concatenated, left, right, padded, expanded

        module = IndexingModule().eval()
        outputs = module(x, index)
        for output in outputs:
            print(output.shape)

        duplicate_index = torch.tensor([[1, 1]])
        duplicate_values = torch.tensor([[3.0, 7.0]])
        print("duplicate Scatter last-write behavior:", torch.zeros(1, 3).scatter(1, duplicate_index, duplicate_values))
        """
    ),
    md("## ONNX：索引与组合节点"),
    code(
        """
        model_path = export_torch_model(
            module,
            (x, index),
            artifact_path("indexing/indexing.onnx"),
            input_names=["x", "index"],
            output_names=["gather", "scatter", "slice", "concat", "left", "right", "pad", "expand"],
        )
        nodes = onnx_node_types(model_path)
        print(nodes)
        for family in ("Gather", "Scatter", "Slice", "Concat", "Split", "Pad", "Expand"):
            assert any(node.startswith(family) for node in nodes)

        ort_outputs = run_ort(model_path, {"x": x_np, "index": index_np})
        for expected, actual in zip(outputs, ort_outputs):
            np.testing.assert_allclose(expected.numpy(), actual)
        """
    ),
    md("## 部署注意点"),
    code(
        """
        print(benchmark(lambda: np.take_along_axis(x_np, index_np, axis=1), warmup=5, iterations=50))
        print("Gather/Scatter 常受随机访存限制；重复 Scatter 索引的确定性要查清框架与硬件语义。")
        """
    ),
    md(
        """
        ## 实验结论

        这类算子主要改变数据位置与 shape，而不是执行密集计算。动态索引、越界检查和
        重复写入语义通常比算术误差更值得关注。
        """
    ),
)


LOSS_CELLS = (
    topic_header(
        "损失函数实验：CrossEntropy、BCE、MSE 与 KLDiv",
        "比较朴素公式和数值稳定公式，并观察不同损失产生的梯度。",
        (
            "loss-functions/stable-cross-entropy.png",
            "loss-functions/bce-saturation.png",
            "loss-functions/loss-gradients.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：稳定的 CrossEntropy 与 logsumexp"),
    code(
        """
        def stable_cross_entropy(logits, targets):
            shifted = logits - logits.max(axis=-1, keepdims=True)
            logsumexp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
            log_probs = shifted - logsumexp
            return -log_probs[np.arange(targets.size), targets].mean()

        logits_np = np.array([[1000.0, 999.0, 998.0], [-1000.0, -999.0, -998.0]], dtype=np.float32)
        targets_np = np.array([0, 2], dtype=np.int64)
        stable_value = stable_cross_entropy(logits_np, targets_np)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            naive_probs = np.exp(logits_np) / np.exp(logits_np).sum(axis=-1, keepdims=True)
            naive_value = -np.log(naive_probs[np.arange(2), targets_np]).mean()
        print("stable:", stable_value, "naive:", naive_value)
        assert np.isfinite(stable_value)
        """
    ),
    md("## PyTorch：CrossEntropy、BCE、MSE、KLDiv 与 backward"),
    code(
        """
        logits = torch.tensor(logits_np, requires_grad=True)
        targets = torch.tensor(targets_np)
        ce = F.cross_entropy(logits, targets)

        binary_logits = torch.tensor([8.0, -8.0, 0.0], requires_grad=True)
        binary_targets = torch.tensor([1.0, 0.0, 1.0])
        bce = F.binary_cross_entropy_with_logits(binary_logits, binary_targets)

        prediction = torch.tensor([0.2, 0.9], requires_grad=True)
        regression_target = torch.tensor([0.0, 1.0])
        mse = F.mse_loss(prediction, regression_target)

        log_probs = F.log_softmax(torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True), dim=-1)
        target_probs = torch.tensor([[0.1, 0.2, 0.7]])
        kldiv = F.kl_div(log_probs, target_probs, reduction="batchmean")

        total = ce + bce + mse + kldiv
        total.backward()
        print({"CrossEntropy": ce.item(), "BCE": bce.item(), "MSE": mse.item(), "KLDiv": kldiv.item()})
        print("CE gradient:", logits.grad)
        """
    ),
    md("## ONNX：SoftmaxCrossEntropyLoss 标准节点"),
    code(
        """
        import onnx
        from onnx import TensorProto, helper

        graph = helper.make_graph(
            [helper.make_node("SoftmaxCrossEntropyLoss", ["logits", "labels"], ["loss"], reduction="mean")],
            "cross_entropy",
            [
                helper.make_tensor_value_info("logits", TensorProto.FLOAT, [2, 3]),
                helper.make_tensor_value_info("labels", TensorProto.INT64, [2]),
            ],
            [helper.make_tensor_value_info("loss", TensorProto.FLOAT, [])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 10
        onnx.checker.check_model(model)
        model_path = artifact_path("loss/cross_entropy.onnx")
        onnx.save(model, model_path)
        print(onnx_node_types(model_path))
        ort_loss = run_ort(model_path, {"logits": logits_np, "labels": targets_np})[0]
        print(compare_outputs(np.array(ce.detach()), ort_loss))
        np.testing.assert_allclose(ort_loss, ce.detach().numpy(), rtol=1e-5, atol=1e-6)
        """
    ),
    md("## 部署注意点"),
    code(
        """
        print(benchmark(lambda: stable_cross_entropy(logits_np, targets_np), warmup=5, iterations=50))
        print("训练图中的 loss 和 backward 通常不进入推理部署；稳定公式仍解释了 LogSoftmax 等前后处理。")
        """
    ),
    md(
        """
        ## 实验结论

        CrossEntropy 和 BCE 应使用融合、稳定实现，避免先显式计算概率再取对数。
        MSE 对大残差更敏感；KLDiv 的输入约定通常是 log probability 与 probability。
        """
    ),
)


VISION_CELLS = (
    topic_header(
        "检测与视觉算子实验：NMS、ROIAlign 与 Resize",
        "理解边界框抑制、ROI 采样和不同 Resize 坐标模式。",
        (
            "detection-vision-operators/nms-suppression-steps.png",
            "detection-vision-operators/roi-align-sampling.png",
            "detection-vision-operators/resize-coordinate-mapping.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：IoU 与 NonMaxSuppression"),
    code(
        """
        def iou(box, boxes):
            top_left = np.maximum(box[:2], boxes[:, :2])
            bottom_right = np.minimum(box[2:], boxes[:, 2:])
            wh = np.maximum(bottom_right - top_left, 0)
            intersection = wh[:, 0] * wh[:, 1]
            area_a = np.prod(box[2:] - box[:2])
            area_b = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            return intersection / np.maximum(area_a + area_b - intersection, 1e-12)

        def numpy_nms(boxes, scores, threshold):
            order = np.argsort(scores)[::-1]
            keep = []
            while order.size:
                current = order[0]
                keep.append(int(current))
                if order.size == 1:
                    break
                remaining = order[1:]
                order = remaining[iou(boxes[current], boxes[remaining]) <= threshold]
            return keep

        boxes_np = np.array([[0, 0, 2, 2], [0.2, 0.2, 2.2, 2.2], [3, 3, 5, 5]], dtype=np.float32)
        scores_np = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        expected_keep = numpy_nms(boxes_np, scores_np, 0.5)
        print("keep:", expected_keep)
        """
    ),
    md("## PyTorch：基础实现与 torchvision 可选对照"),
    code(
        """
        if CAPS["torchvision"]:
            from torchvision.ops import nms
            tv_keep = nms(torch.tensor(boxes_np), torch.tensor(scores_np), 0.5).tolist()
            assert set(tv_keep) == set(expected_keep)
            print("torchvision NMS:", tv_keep)
        else:
            print("SKIPPED: torchvision.ops is unavailable or its optional native dependencies are broken.")

        feature = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        resized = F.interpolate(feature, size=(2, 2), mode="bilinear", align_corners=False)
        print("PyTorch Resize:", resized)
        """
    ),
    md("## ONNX：NonMaxSuppression、RoiAlign 与 Resize 标准图"),
    code(
        """
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        def save_model(nodes, inputs, outputs, initializers, name):
            graph = helper.make_graph(nodes, name, inputs, outputs, initializer=initializers)
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
            model.ir_version = 10
            onnx.checker.check_model(model)
            path = artifact_path(f"vision/{name}.onnx")
            onnx.save(model, path)
            return path

        nms_path = save_model(
            [helper.make_node("NonMaxSuppression", ["boxes", "scores", "max_output", "iou_threshold", "score_threshold"], ["selected"])],
            [
                helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, 3, 4]),
                helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 1, 3]),
            ],
            [helper.make_tensor_value_info("selected", TensorProto.INT64, [None, 3])],
            [
                numpy_helper.from_array(np.array(3, dtype=np.int64), "max_output"),
                numpy_helper.from_array(np.array(0.5, dtype=np.float32), "iou_threshold"),
                numpy_helper.from_array(np.array(0.0, dtype=np.float32), "score_threshold"),
            ],
            "nms",
        )
        selected = run_ort(nms_path, {"boxes": boxes_np[None], "scores": scores_np[None, None]})[0]
        assert set(selected[:, 2].tolist()) == set(expected_keep)

        roi_path = save_model(
            [helper.make_node("RoiAlign", ["x", "rois", "batch_indices"], ["y"], output_height=2, output_width=2, sampling_ratio=2, spatial_scale=1.0)],
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4]),
                helper.make_tensor_value_info("rois", TensorProto.FLOAT, [1, 4]),
                helper.make_tensor_value_info("batch_indices", TensorProto.INT64, [1]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 2])],
            [],
            "roi_align",
        )
        roi_output = run_ort(
            roi_path,
            {
                "x": feature.numpy(),
                "rois": np.array([[0, 0, 3, 3]], dtype=np.float32),
                "batch_indices": np.array([0], dtype=np.int64),
            },
        )[0]

        resize_path = save_model(
            [helper.make_node("Resize", ["x", "", "", "sizes"], ["y"], mode="linear", coordinate_transformation_mode="half_pixel")],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 2])],
            [numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.int64), "sizes")],
            "resize",
        )
        resize_output = run_ort(resize_path, {"x": feature.numpy()})[0]
        np.testing.assert_allclose(resize_output, resized.numpy(), rtol=1e-5, atol=1e-5)
        print({"NMS": selected, "RoiAlign": roi_output, "Resize": resize_output})
        """
    ),
    md("## 部署注意点"),
    code(
        """
        print("NMS tie scores may produce a different valid order; compare selected sets.")
        print("RoiAlign and Resize must match coordinate_transformation_mode, align_corners and sampling settings.")
        """
    ),
    md(
        """
        ## 实验结论

        视觉算子的主要兼容风险不是浮点容差，而是坐标约定、框格式、采样位置和阈值边界。
        ONNX 标准图可作为 torchvision 导出不可用时的稳定验证路径。
        """
    ),
)


PRECISION_CELLS = (
    topic_header(
        "数值精度实验：FP32、FP16、BF16 与 INT8",
        "观察动态范围、舍入、溢出、下溢、catastrophic cancellation 和累加误差。",
        (
            "numeric-precision/floating-point-range.png",
            "numeric-precision/rounding-spacing.png",
            "numeric-precision/accumulation-error.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：范围、舍入与 catastrophic cancellation"),
    code(
        """
        for dtype in (np.float32, np.float16):
            info = np.finfo(dtype)
            print(dtype.__name__, "max=", info.max, "tiny=", info.tiny, "eps=", info.eps)

        with np.errstate(over="ignore", under="ignore"):
            print("FP16 overflow:", np.float16(60000) * np.float16(2))
            print("FP16 underflow:", np.float16(1e-4) * np.float16(1e-4))

        a = np.float32(1_000_000.0)
        b = np.float32(999_999.9)
        print("catastrophic cancellation:", a - b, "expected about 0.1")

        values = np.full(10000, 0.1, dtype=np.float16)
        print("FP16 sum:", values.sum(dtype=np.float16), "FP32 accumulator:", values.sum(dtype=np.float32))
        """
    ),
    md("## PyTorch：FP32、FP16 与 BF16"),
    code(
        """
        source = torch.linspace(-4, 4, 17)
        for dtype, name in ((torch.float32, "FP32"), (torch.float16, "FP16"), (torch.bfloat16, "BF16")):
            converted = source.to(dtype).float()
            print(name, compare_outputs(source.numpy(), converted.numpy()))

        def quantize_int8(x, scale, zero_point=0):
            q = np.clip(np.round(x / scale) + zero_point, -128, 127).astype(np.int8)
            return q

        def dequantize_int8(q, scale, zero_point=0):
            return (q.astype(np.float32) - zero_point) * scale

        q = quantize_int8(source.numpy(), scale=0.05)
        restored = dequantize_int8(q, scale=0.05)
        print("INT8:", q)
        print(compare_outputs(source.numpy(), restored))
        """
    ),
    md("## ONNX：QuantizeLinear / DequantizeLinear"),
    code(
        """
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        graph = helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["x", "scale", "zero_point"], ["q"]),
                helper.make_node("DequantizeLinear", ["q", "scale", "zero_point"], ["y"]),
            ],
            "qdq_precision",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [17])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [17])],
            initializer=[
                numpy_helper.from_array(np.array(0.05, dtype=np.float32), "scale"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zero_point"),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 10
        onnx.checker.check_model(model)
        model_path = artifact_path("precision/qdq.onnx")
        onnx.save(model, model_path)
        ort_restored = run_ort(model_path, {"x": source.numpy()})[0]
        np.testing.assert_allclose(ort_restored, restored)
        print(onnx_node_types(model_path), compare_outputs(source.numpy(), ort_restored))
        """
    ),
    md("## 部署注意点"),
    code(
        """
        print("BF16 keeps FP32-like exponent range but fewer mantissa bits; FP16 has more mantissa bits but much less range.")
        print("INT8 requires an explicit scale/zero-point contract and often benefits from per-channel weight scales.")
        """
    ),
    md(
        """
        ## 实验结论

        精度选择必须同时看动态范围、有效数字和 accumulator。低精度模型的关键不是
        “能否表示每个值”，而是误差是否在任务容忍范围内并被硬件 kernel 真正加速。
        """
    ),
)


PTQ_CELLS = (
    topic_header(
        "量化算子实验：QDQ、动态 PTQ 与静态 PTQ",
        "从手写 scale/zero-point 到 ONNX Runtime quantize_dynamic、quantize_static 与 CalibrationDataReader。",
        (
            "quantization-qdq-ptq/qdq-flow.png",
            "quantization-qdq-ptq/calibration-range.png",
            "quantization-qdq-ptq/ptq-model-comparison.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：QDQ 参考实现"),
    code(
        """
        def qdq(x, scale, zero_point=0):
            q = np.clip(np.round(x / scale) + zero_point, -128, 127).astype(np.int8)
            return q, (q.astype(np.float32) - zero_point) * scale

        calibration = np.linspace(-2.0, 2.0, 100, dtype=np.float32)
        scale = max(abs(calibration.min()), abs(calibration.max())) / 127
        q, restored = qdq(calibration, scale)
        print("scale:", scale, compare_outputs(calibration, restored))
        """
    ),
    md("## PyTorch：导出小型 MLP"),
    code(
        """
        class TinyMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.Linear(8, 16),
                    torch.nn.ReLU(),
                    torch.nn.Linear(16, 4),
                )

            def forward(self, x):
                return self.layers(x)

        model = TinyMLP().eval()
        sample = torch.randn(4, 8)
        fp32_path = export_torch_model(
            model,
            (sample,),
            artifact_path("ptq/tiny_mlp_fp32.onnx"),
            input_names=["x"],
            output_names=["y"],
        )
        reference = run_ort(fp32_path, {"x": sample.numpy()})[0]
        print(onnx_node_types(fp32_path))
        """
    ),
    md("## ONNX Runtime：quantize_dynamic、quantize_static 与 QDQ"),
    code(
        """
        import logging
        import onnx
        from onnxruntime.quantization import (
            CalibrationDataReader,
            QuantFormat,
            QuantType,
            quantize_dynamic,
            quantize_static,
        )

        dynamic_path = artifact_path("ptq/tiny_mlp_dynamic.onnx")
        static_path = artifact_path("ptq/tiny_mlp_static_qdq.onnx")

        class TinyCalibrationReader(CalibrationDataReader):
            def __init__(self):
                self.samples = iter(
                    [{"x": np.random.default_rng(i).normal(size=(4, 8)).astype(np.float32)}
                     for i in range(4)]
                )

            def get_next(self):
                return next(self.samples, None)

        results = {}
        logging.disable(logging.WARNING)
        try:
            quantization_model = onnx.load(fp32_path)
            quantize_dynamic(quantization_model, dynamic_path, weight_type=QuantType.QInt8)
            dynamic_output = run_ort(dynamic_path, {"x": sample.numpy()})[0]
            results["dynamic"] = {
                "nodes": onnx_node_types(dynamic_path),
                "error": compare_outputs(reference, dynamic_output),
                "bytes": dynamic_path.stat().st_size,
            }
        except Exception as exc:
            print("SKIPPED dynamic PTQ:", type(exc).__name__, exc)

        try:
            quantization_model = onnx.load(fp32_path)
            quantize_static(
                quantization_model,
                static_path,
                TinyCalibrationReader(),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
            )
            static_output = run_ort(static_path, {"x": sample.numpy()})[0]
            results["static QDQ"] = {
                "nodes": onnx_node_types(static_path),
                "error": compare_outputs(reference, static_output),
                "bytes": static_path.stat().st_size,
            }
        except Exception as exc:
            print("SKIPPED static PTQ:", type(exc).__name__, exc)
        finally:
            logging.disable(logging.NOTSET)

        print("FP32 bytes:", fp32_path.stat().st_size)
        print(results)
        """
    ),
    md("## 部署注意点"),
    code(
        """
        fp32_timing = benchmark(lambda: run_ort(fp32_path, {"x": sample.numpy()}), warmup=2, iterations=10)
        print("FP32 timing:", fp32_timing)
        print("小模型的 QDQ 开销可能抵消 INT8 kernel 收益；性能结论必须在目标 CPU 上压测。")
        """
    ),
    md(
        """
        ## 实验结论

        动态 PTQ 运行时确定激活 scale，静态 PTQ 依赖代表性校准数据。QDQ 图更接近
        “浮点图中显式标注量化边界”，便于后端融合和调试。
        """
    ),
)


QAT_CELLS = (
    topic_header(
        "量化训练实验：FakeQuant、Observer、STE 与 QAT",
        "用可解释的小模型观察量化感知训练如何适应舍入误差。",
        (
            "quantization-qat/fake-quant-staircase.png",
            "quantization-qat/ste-gradient.png",
            "quantization-qat/ptq-qat-loss.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：observer 与 FakeQuant"),
    code(
        """
        def observer(x):
            bound = max(abs(float(np.min(x))), abs(float(np.max(x))))
            return max(bound / 127, 1e-8)

        def fake_quant_numpy(x, scale):
            q = np.clip(np.round(x / scale), -128, 127)
            return q * scale

        values = np.linspace(-1, 1, 21, dtype=np.float32)
        observed_scale = observer(values)
        print("observer scale:", observed_scale)
        print(fake_quant_numpy(values, observed_scale))
        """
    ),
    md("## PyTorch：STE FakeQuant 与短 QAT"),
    code(
        """
        class StraightThroughRound(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return torch.round(x)

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        class FakeQuant(torch.nn.Module):
            def forward(self, x):
                scale = x.detach().abs().max().clamp_min(1e-8) / 127
                q = StraightThroughRound.apply(x / scale).clamp(-128, 127)
                return q * scale

        class QATLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 1)
                self.fake_quant = FakeQuant()

            def forward(self, x):
                weight = self.fake_quant(self.linear.weight)
                return F.linear(self.fake_quant(x), weight, self.linear.bias)

        train_x = torch.randn(64, 4)
        train_y = train_x.sum(dim=1, keepdim=True)
        qat_model = QATLinear()
        optimizer = torch.optim.SGD(qat_model.parameters(), lr=0.1)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            loss = F.mse_loss(qat_model(train_x), train_y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        print("QAT loss:", losses[0], "->", losses[-1])
        assert losses[-1] < losses[0]
        """
    ),
    md("## ONNX：QDQ 推理图"),
    code(
        """
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        graph = helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"]),
                helper.make_node("DequantizeLinear", ["q", "scale", "zero"], ["y"]),
            ],
            "qat_qdq",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [21])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [21])],
            initializer=[
                numpy_helper.from_array(np.array(observed_scale, dtype=np.float32), "scale"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zero"),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 10
        onnx.checker.check_model(model)
        qdq_path = artifact_path("qat/qat_qdq.onnx")
        onnx.save(model, qdq_path)
        output = run_ort(qdq_path, {"x": values})[0]
        np.testing.assert_allclose(output, fake_quant_numpy(values, observed_scale), atol=1e-6)
        print(onnx_node_types(qdq_path))
        """
    ),
    md("## 部署注意点"),
    code(
        """
        probe = torch.tensor([0.2, 0.7], requires_grad=True)
        FakeQuant()(probe).sum().backward()
        print("STE gradient:", probe.grad)
        print("QAT trains with fake quantization but deployment still needs a backend-compatible QDQ or quantized graph.")
        """
    ),
    md(
        """
        ## 实验结论

        observer 决定量化范围，FakeQuant 在前向模拟误差，STE 在反向近似舍入梯度。
        QAT 的价值是让参数适应量化噪声，而不是消除量化误差。
        """
    ),
)


TRANSFORMER_CELLS = (
    topic_header(
        "Transformer 核心算子实验：RoPE、KV Cache、MQA/GQA 与 SwiGLU",
        "验证旋转位置编码、缓存解码一致性、头共享和门控前馈网络。",
        (
            "transformer-core-operators/rope-rotation.png",
            "transformer-core-operators/kv-cache-growth.png",
            "transformer-core-operators/gqa-head-sharing.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：RoPE 与范数保持"),
    code(
        """
        def rope(x, position, base=10000.0):
            half = x.shape[-1] // 2
            frequency = 1.0 / (base ** (np.arange(half) / half))
            angle = position * frequency
            first, second = x[..., :half], x[..., half:]
            return np.concatenate(
                [first * np.cos(angle) - second * np.sin(angle),
                 first * np.sin(angle) + second * np.cos(angle)],
                axis=-1,
            )

        vector = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float32)
        rotated = rope(vector, position=3)
        np.testing.assert_allclose(np.linalg.norm(vector), np.linalg.norm(rotated), rtol=1e-6)
        print("RoPE:", rotated)
        """
    ),
    md("## PyTorch：KV Cache、MHA、MQA、GQA 与 SwiGLU"),
    code(
        """
        def causal_attention(q, k, v):
            scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
            mask = torch.triu(torch.ones_like(scores, dtype=torch.bool), diagonal=1)
            return torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1) @ v

        tokens, dim = 6, 8
        q = torch.randn(tokens, dim)
        k = torch.randn(tokens, dim)
        v = torch.randn(tokens, dim)
        full = causal_attention(q, k, v)
        cached = []
        for step in range(tokens):
            scores = q[step:step + 1] @ k[:step + 1].T / math.sqrt(dim)
            cached.append(torch.softmax(scores, dim=-1) @ v[:step + 1])
        cached = torch.cat(cached, dim=0)
        torch.testing.assert_close(full, cached)
        print("KV Cache matches full causal attention.")

        batch, sequence, head_dim = 2, 16, 8
        for name, q_heads, kv_heads in (("MHA", 8, 8), ("GQA", 8, 2), ("MQA", 8, 1)):
            cache_bytes = 2 * batch * sequence * kv_heads * head_dim * 4
            print(name, "Q heads", q_heads, "KV heads", kv_heads, "cache bytes", cache_bytes)

        class SwiGLU(torch.nn.Module):
            def forward(self, x, gate):
                return F.silu(gate) * x

        swiglu = SwiGLU().eval()
        swiglu_x = torch.randn(2, 4)
        swiglu_gate = torch.randn(2, 4)
        swiglu_output = swiglu(swiglu_x, swiglu_gate)
        """
    ),
    md("## ONNX：SwiGLU 基础算子组合"),
    code(
        """
        model_path = export_torch_model(
            swiglu,
            (swiglu_x, swiglu_gate),
            artifact_path("transformer/swiglu.onnx"),
            input_names=["x", "gate"],
            output_names=["y"],
        )
        nodes = onnx_node_types(model_path)
        print(nodes)
        ort_output = run_ort(model_path, {"x": swiglu_x.numpy(), "gate": swiglu_gate.numpy()})[0]
        np.testing.assert_allclose(ort_output, swiglu_output.numpy(), rtol=1e-5, atol=1e-6)
        """
    ),
    md("## 部署注意点"),
    code(
        """
        print("KV Cache grows linearly with sequence length and KV head count.")
        print("GQA/MQA reduce cache bandwidth; RoPE and SwiGLU are often fused into larger Transformer kernels.")
        """
    ),
    md(
        """
        ## 实验结论

        RoPE 是成对维度上的旋转；KV Cache 用空间换取自回归解码计算；MQA/GQA 通过共享
        K/V 头降低缓存；SwiGLU 通常导出为 Sigmoid、Mul 等基础算子组合。
        """
    ),
)


EFFICIENT_ATTENTION_CELLS = (
    topic_header(
        "高效注意力实验：online softmax、blockwise 与 FlashAttention",
        "实现 CPU 可运行的分块 attention，并与标准 scaled dot-product attention 比较。",
        (
            "efficient-attention/attention-memory.png",
            "efficient-attention/online-softmax.png",
            "efficient-attention/blockwise-attention-flow.png",
        ),
    ),
    SETUP_CELL,
    md("## NumPy：标准 Attention 的中间矩阵"),
    code(
        """
        sequence, dim = 32, 16
        rng = np.random.default_rng(42)
        q_np = rng.normal(size=(sequence, dim)).astype(np.float32)
        k_np = rng.normal(size=(sequence, dim)).astype(np.float32)
        v_np = rng.normal(size=(sequence, dim)).astype(np.float32)
        score_bytes = sequence * sequence * np.dtype(np.float32).itemsize
        print("score matrix bytes:", score_bytes)
        """
    ),
    md("## PyTorch：scaled_dot_product_attention 与 blockwise online softmax"),
    code(
        """
        def standard_attention(q, k, v):
            scores = q @ k.T / math.sqrt(q.shape[-1])
            return torch.softmax(scores, dim=-1) @ v

        def online_softmax_update(m_prev, l_prev, block_scores):
            m_block = block_scores.max(dim=-1).values
            m_new = torch.maximum(m_prev, m_block)
            alpha = torch.exp(m_prev - m_new)
            block_exp = torch.exp(block_scores - m_new.unsqueeze(-1))
            l_new = alpha * l_prev + block_exp.sum(dim=-1)
            return m_new, l_new, block_exp, alpha

        def blockwise_attention(q, k, v, block_size=8):
            rows, value_dim = q.shape[0], v.shape[-1]
            m = torch.full((rows,), float("-inf"), dtype=q.dtype)
            l = torch.zeros(rows, dtype=q.dtype)
            accumulator = torch.zeros((rows, value_dim), dtype=q.dtype)
            scale = math.sqrt(q.shape[-1])
            for start in range(0, k.shape[0], block_size):
                k_block = k[start:start + block_size]
                v_block = v[start:start + block_size]
                scores = q @ k_block.T / scale
                m_new, l_new, block_exp, alpha = online_softmax_update(m, l, scores)
                accumulator = accumulator * alpha[:, None] + block_exp @ v_block
                m, l = m_new, l_new
            return accumulator / l[:, None]

        q = torch.tensor(q_np)
        k = torch.tensor(k_np)
        v = torch.tensor(v_np)
        standard = standard_attention(q, k, v)
        blockwise = blockwise_attention(q, k, v)
        torch.testing.assert_close(standard, blockwise, rtol=1e-5, atol=1e-5)

        sdpa = F.scaled_dot_product_attention(
            q[None, None], k[None, None], v[None, None]
        )[0, 0]
        torch.testing.assert_close(standard, sdpa, rtol=1e-5, atol=1e-5)
        print(compare_outputs(standard.numpy(), blockwise.numpy()))
        """
    ),
    md("## ONNX：标准 Attention 图"),
    code(
        """
        class AttentionModule(torch.nn.Module):
            def forward(self, q, k, v):
                scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
                return torch.softmax(scores, dim=-1) @ v

        module = AttentionModule().eval()
        model_path = export_torch_model(
            module,
            (q, k, v),
            artifact_path("attention/standard_attention.onnx"),
            input_names=["q", "k", "v"],
            output_names=["context"],
        )
        print(onnx_node_types(model_path))
        ort_output = run_ort(model_path, {"q": q_np, "k": k_np, "v": v_np})[0]
        np.testing.assert_allclose(ort_output, standard.numpy(), rtol=1e-5, atol=1e-5)
        """
    ),
    md("## 部署注意点"),
    code(
        """
        print("standard:", benchmark(lambda: standard_attention(q, k, v), warmup=2, iterations=10))
        print("blockwise teaching implementation:", benchmark(lambda: blockwise_attention(q, k, v), warmup=2, iterations=10))
        if CAPS["cuda"]:
            print("CUDA available: fused scaled_dot_product_attention can select a FlashAttention-style kernel.")
        else:
            print("SKIPPED: CUDA/FlashAttention kernel benchmark; CPU correctness experiment is complete.")
        """
    ),
    md(
        """
        ## 实验结论

        FlashAttention 的关键不是改变 attention 公式，而是通过分块、online softmax 和融合
        减少对完整 score/probability 矩阵的显存读写。这里的 blockwise 实现验证数学一致性，
        不声称达到专用 kernel 的性能。
        """
    ),
)


TOPICS = {
    "elementwise-broadcasting": Topic(
        "elementwise-broadcasting",
        "基础与广播算子",
        "elementwise-broadcasting.ipynb",
        "基础与广播算子",
        ELEMENTWISE_CELLS,
    ),
    "reduction-operators": Topic(
        "reduction-operators",
        "Reduce算子",
        "reduction-operators.ipynb",
        "Reduce算子",
        REDUCTION_CELLS,
    ),
    "indexing-composition": Topic(
        "indexing-composition",
        "索引与组合算子",
        "indexing-composition.ipynb",
        "索引与组合算子",
        INDEXING_CELLS,
    ),
    "loss-functions": Topic(
        "loss-functions",
        "损失函数",
        "loss-functions.ipynb",
        "损失函数",
        LOSS_CELLS,
    ),
    "detection-vision-operators": Topic(
        "detection-vision-operators",
        "检测与视觉算子",
        "detection-vision-operators.ipynb",
        "检测与视觉算子",
        VISION_CELLS,
    ),
    "numeric-precision": Topic(
        "numeric-precision",
        "数值精度",
        "numeric-precision.ipynb",
        "数值精度",
        PRECISION_CELLS,
    ),
    "quantization-qdq-ptq": Topic(
        "quantization-qdq-ptq",
        "量化算子",
        "quantization-qdq-ptq.ipynb",
        "量化算子",
        PTQ_CELLS,
    ),
    "quantization-qat": Topic(
        "quantization-qat",
        "量化训练",
        "quantization-qat.ipynb",
        "量化训练",
        QAT_CELLS,
    ),
    "transformer-core-operators": Topic(
        "transformer-core-operators",
        "Transformer核心算子",
        "transformer-core-operators.ipynb",
        "Transformer核心算子",
        TRANSFORMER_CELLS,
    ),
    "efficient-attention": Topic(
        "efficient-attention",
        "高效注意力",
        "efficient-attention.ipynb",
        "高效注意力",
        EFFICIENT_ATTENTION_CELLS,
    ),
}


def build_notebook(topic: Topic) -> nbformat.NotebookNode:
    cells = []
    for index, cell in enumerate(topic.cells):
        copied_cell = copy.deepcopy(cell)
        copied_cell.id = f"{topic.slug}-{index:02d}"
        cells.append(copied_cell)

    return nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
    )


def write_topic(topic: Topic) -> Path:
    topic.path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(build_notebook(topic), topic.path)
    return topic.path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build runnable operator notebooks.")
    parser.add_argument(
        "--topics",
        nargs="*",
        choices=sorted(TOPICS),
        help="Only build selected topic slugs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = args.topics or list(TOPICS)
    for slug in selected:
        path = write_topic(TOPICS[slug])
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
