# 算子内容补全设计

## 目标

在现有算子知识库基础上补齐基础张量操作、损失函数、检测与视觉算子、数值精度、量化和 Transformer 部署算子，并将新专题建设为可运行的实验 notebook。

每个核心实验应能在 CPU 环境完成。CUDA、TensorRT 和专用 FlashAttention kernel 仅作为条件式扩展，不作为基础验收条件。

## 范围

新增以下 10 个专题：

| 目录 | Notebook | 主要内容 |
|---|---|---|
| 基础与广播算子 | `elementwise-broadcasting.ipynb` | Add、Sub、Mul、Div、Pow、Clip、Where、广播 |
| Reduce算子 | `reduction-operators.ipynb` | ReduceSum、ReduceMean、ReduceMax、ArgMax、axes、keepdims |
| 索引与组合算子 | `indexing-composition.ipynb` | Gather、Scatter、Slice、Concat、Split、Pad、Expand |
| 损失函数 | `loss-functions.ipynb` | CrossEntropy、BCE、MSE、KLDiv、数值稳定性、梯度 |
| 检测与视觉算子 | `detection-vision-operators.ipynb` | NMS、ROIAlign、Resize、坐标和插值模式 |
| 数值精度 | `numeric-precision.ipynb` | FP32、FP16、BF16、INT8、范围、舍入、累加误差 |
| 量化算子 | `quantization-qdq-ptq.ipynb` | Scale、zero-point、Q/DQ、动态和静态 PTQ |
| 量化训练 | `quantization-qat.ipynb` | FakeQuant、observer、STE、QAT 与 PTQ 对比 |
| Transformer核心算子 | `transformer-core-operators.ipynb` | RoPE、KV Cache、MHA/MQA/GQA、SwiGLU |
| 高效注意力 | `efficient-attention.ipynb` | 标准 attention、在线 softmax、分块 attention、FlashAttention 原理 |

本轮不重写现有算子 notebook。现有内容只在新增总索引时被链接。

## 目录结构

每个专题沿用当前知识库的组织方式：

```text
机器学习/算子/<专题>/
  <topic>.ipynb
  images/<topic>/
    *.png
  scripts/
    generate_<topic>_figures.py
```

新增共享目录：

```text
机器学习/算子/_shared/
  operator_experiments.py
```

新增工程入口：

```text
机器学习/算子/README.md
requirements-operators.txt
scripts/validate_operator_notebooks.py
```

`operator_experiments.py` 只承载跨专题重复且稳定的实验能力，不承载算子本身的教学实现。它提供：

- 固定随机种子。
- 环境和可选硬件能力检测。
- PyTorch 模型导出到 ONNX。
- ONNX 模型检查、shape inference 和节点类型提取。
- ONNX Runtime CPU 推理。
- NumPy、PyTorch 与 ORT 输出误差比较。
- CPU 预热与基准计时。
- 临时模型产物目录管理。

算子的 NumPy 手写实现保留在各 notebook 中，以便读者直接看到公式与代码的对应关系。

## Notebook 统一结构

每篇 notebook 使用以下章节：

1. 学习目标和依赖。
2. 原理、公式与 shape 规则。
3. NumPy 手写实现。
4. PyTorch 数值对照。
5. 梯度实验，适用于可微算子。
6. ONNX 导出或标准 ONNX 建图。
7. ONNX graph 节点与属性检查。
8. ONNX Runtime CPU 输出一致性。
9. 边界条件和预期失败案例。
10. CPU 小规模 benchmark。
11. 部署、精度和 kernel 注意点。
12. 可选硬件实验。
13. 实验结论。

不是所有算子都需要梯度或性能实验。对于索引、NMS、ArgMax 等离散算子，对应章节应明确解释不可微、梯度无意义或 benchmark 解释价值有限，而不是提供人为构造的实验。

## 分层实验

### 基础层

所有专题必须提供：

- NumPy 或等价的透明参考实现。
- PyTorch 对照。
- ONNX graph 检查。
- ORT CPU 执行或明确说明该算子为何不适合该执行路径。
- shape、dtype、误差与异常输入观察。

### 专项层

- 广播：合法 shape、非法 shape、标量广播、尾维对齐。
- Reduce：不同 axes、`keepdims`、空维、FP16 累加误差。
- 索引组合：负轴、重复索引、越界、动态索引和常量折叠。
- 损失：极端 logits、稳定版本与朴素版本、梯度大小。
- 检测视觉：IoU 阈值、坐标格式、ROI 采样、Resize 坐标变换。
- 数值精度：溢出、下溢、舍入、灾难性消减和累加。
- PTQ：动态量化、静态 QDQ、校准数据、误差和模型大小。
- QAT：FakeQuant、STE、短训练过程和导出后的 Q/DQ 图。
- Transformer：位置旋转性质、缓存前后输出一致性、头共享和 shape。
- 高效注意力：标准实现与分块实现一致性、内存复杂度估算。

### 可选硬件层

CUDA、TensorRT 和专用 FlashAttention 包均先检测能力。条件不满足时，单元格输出清晰的 `SKIPPED` 说明，不抛出导致 notebook 执行失败的异常。

## ONNX 导出策略

普通 PyTorch 算子优先使用当前推荐的 `torch.onnx.export(..., dynamo=True)` 导出路径，并设置与安装的 ONNX Runtime 兼容的 opset。

对于 NMS、ROIAlign、QuantizeLinear、DequantizeLinear 等容易受 PyTorch 或 torchvision 导出器版本影响的算子，提供两条路径：

1. PyTorch/torchvision 用于语义与数值实验。
2. ONNX Helper 直接构建标准 ONNX graph，用于稳定地检查节点属性和执行 ORT CPU 验证。

如果某个 PyTorch 导出路径在支持版本上可用，可以作为扩展对照，但不能替代直接建图的稳定实验。

导出的 `.onnx` 文件和临时 benchmark 产物写入系统临时目录或仓库内被忽略的 `.artifacts/` 目录，不作为学习资料提交。

## 数值与误差策略

每个专题明确自己的误差标准，不使用全局单一容差：

- FP32 基础算子通常使用 `rtol=1e-5`、`atol=1e-6`。
- FP16/BF16 使用更宽容差，并同时报告最大绝对误差和最大相对误差。
- 量化模型以误差分布、任务输出差异和模型大小为主，不要求逐元素严格相等。
- NMS 对分数完全相同的框可能存在合法的顺序差异，比较保留集合而非固定顺序。
- Resize 和 ROIAlign 明确坐标模式、对齐设置和采样参数后再比较。

所有随机实验固定种子，并使用小输入控制 CPU 执行时间。

## 量化实验

PTQ notebook 使用 ONNX Runtime 量化 API：

- `quantize_dynamic` 展示权重动态量化。
- `quantize_static` 和小型 `CalibrationDataReader` 展示静态 QDQ。
- 检查 `QuantizeLinear`、`DequantizeLinear` 或量化 operator 节点。
- 比较 FP32 与 INT8 模型大小、输出误差和 CPU 延迟。
- 明确量化性能收益依赖 CPU 指令集、模型规模和 Q/DQ 开销。

QAT notebook 使用 PyTorch 可解释的小模型：

- observer 估计范围。
- FakeQuant 模拟量化误差。
- STE 解释反向传播近似。
- 短训练展示 QAT 对量化误差的适应。
- 导出或直接构建 Q/DQ ONNX graph，使用 ORT CPU 验证推理。

INT4 只作为可选说明或条件式实验，不纳入基础验收。

## Transformer 与高效注意力实验

Transformer 核心专题使用小尺寸张量：

- RoPE 验证向量范数保持和相对位置信息。
- KV Cache 比较逐 token 缓存解码与完整因果 attention 的最后位置输出。
- MHA、MQA 和 GQA 展示 K/V 头数量、广播方式和缓存大小差异。
- SwiGLU 比较手写公式、PyTorch 模块和导出的基础算子组合。

高效注意力专题不要求安装专用 FlashAttention 包。核心实验实现：

- 标准 scaled dot-product attention。
- 数值稳定的在线 softmax 更新。
- CPU 可运行的分块 attention 教学实现。
- 与标准 attention 的输出误差比较。
- 中间矩阵大小与理论内存开销估算。

若环境支持 CUDA 和 PyTorch fused SDPA，可增加条件式 benchmark，但结果不作为验收条件。

## 图片与教学表达

每个专题至少生成 3 张解释核心机制的静态图片。图片脚本只依赖 NumPy 和 Matplotlib，并固定数据与样式，保证可重复生成。

图片用于解释不容易仅靠代码理解的部分，例如：

- 广播轴对齐。
- Reduce 维度变化。
- Gather/Scatter 数据流。
- 稳定与不稳定损失计算。
- NMS 逐步淘汰框。
- 不同浮点格式的动态范围。
- Q/DQ 数据流。
- FakeQuant 前向与 STE 反向。
- KV Cache 增长和 GQA 头共享。
- 标准 attention 与分块 attention 的内存差异。

## 依赖

`requirements-operators.txt` 至少声明：

- `numpy`
- `matplotlib`
- `torch`
- `torchvision`
- `onnx`
- `onnxruntime`
- `onnxscript`
- `jupyter`
- `nbclient`
- `pytest`

版本约束应根据实际执行环境和导出器兼容性设置，避免无依据地锁死补丁版本。

## 验证

新增 `scripts/validate_operator_notebooks.py`，验证：

- 所有 notebook JSON 合法。
- 每篇新 notebook 至少包含一个 Markdown 单元和一个 code 单元。
- 图片和本地链接存在。
- notebook 不包含意外的大型内嵌输出。
- 共享工具可导入。

执行验证包括：

1. 运行自动结构检查。
2. 运行全部绘图脚本并确认退出码为 0。
3. 使用 `nbclient` 在 CPU 环境执行全部新 notebook。
4. 执行共享工具的 pytest 测试。
5. 再次检查 git diff，确认没有覆盖原有未提交修改。

## 验收标准

- 10 个专题全部存在并遵循统一结构。
- 每篇 notebook 包含实际 code cell，不是纯 Markdown 文档。
- CPU 环境可以执行所有核心实验。
- PyTorch 与 ORT 输出满足专题声明的容差或集合语义。
- 可选硬件实验缺少环境时正常跳过。
- 所有图片可以由对应脚本重新生成。
- 所有本地链接有效。
- 总索引提供推荐阅读顺序和依赖说明。
- 工作区中用户原有未提交修改未被回退或覆盖。

## 参考依据

- PyTorch ONNX exporter：<https://docs.pytorch.org/docs/stable/onnx.html>
- ONNX operator specifications：<https://onnx.ai/onnx/operators/>
- ONNX Runtime quantization：<https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>
- Torchvision operators：<https://docs.pytorch.org/vision/main/ops.html>
