# 算子学习路线

这个目录从数学语义、shape 规则、框架实现和推理部署四个角度整理常用机器学习算子。

## 运行环境

核心实验只要求 CPU。当前机器可以直接使用 Conda 环境：

```powershell
conda run -n intel_npu python scripts/build_operator_notebooks.py
conda run -n intel_npu python scripts/validate_operator_notebooks.py --execute
```

推荐依赖见仓库根目录的 `requirements-operators.txt`。

- `torchvision` 只用于 NMS 等可选对照；导入失败时实验会显示 `SKIPPED`。
- `onnxscript` 用于 PyTorch 新 ONNX exporter；缺失时共享工具自动使用 legacy exporter。
- CUDA、TensorRT 和专用 FlashAttention kernel 都不是核心验收条件。

## 推荐顺序

### 基础张量计算

1. [线性与仿射算子](./线性与仿射算子/linear-affine-operators.ipynb)
2. [基础与广播算子](./基础与广播算子/elementwise-broadcasting.ipynb)
3. [Reduce 算子](./Reduce算子/reduction-operators.ipynb)
4. [索引与组合算子](./索引与组合算子/indexing-composition.ipynb)
5. [Shape 与 Layout](./Shape与Layout算子/shape-layout-operators.ipynb)

### 神经网络核心算子

6. [激活算子](./激活算子/relu-swish-hard-swish.ipynb)
7. [归一化算子](./归一化算子/normalization-operators.ipynb)
8. [卷积算子](./卷积算子/convolution-variants.ipynb)
9. [池化与采样算子](./池化与采样算子/pooling-sampling-operators.ipynb)
10. [损失函数](./损失函数/loss-functions.ipynb)

### 输出、视觉与精度

11. [概率与输出算子](./概率与输出算子/probability-output-operators.ipynb)
12. [检测与视觉算子](./检测与视觉算子/detection-vision-operators.ipynb)
13. [数值精度](./数值精度/numeric-precision.ipynb)
14. [量化算子与 PTQ](./量化算子/quantization-qdq-ptq.ipynb)
15. [量化感知训练](./量化训练/quantization-qat.ipynb)

### Transformer

16. [注意力算子](./注意力算子/attention-operators.ipynb)
17. [Transformer 核心算子](./Transformer核心算子/transformer-core-operators.ipynb)
18. [高效注意力](./高效注意力/efficient-attention.ipynb)

## 新专题实验结构

新增专题统一包含：

1. NumPy 透明参考实现。
2. PyTorch 数值或梯度对照。
3. ONNX 导出或标准 ONNX 建图。
4. ONNX Runtime CPU 输出验证。
5. 边界条件与预期失败案例。
6. CPU 小规模 benchmark。
7. 部署、精度和 kernel 注意点。

notebook 由 `scripts/build_operator_notebooks.py` 生成，公共实验能力位于
`_shared/operator_experiments.py`。不要直接提交 `.artifacts/` 中的临时 ONNX 模型。
