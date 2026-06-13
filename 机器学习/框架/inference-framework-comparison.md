# 推理框架对比与选型

这篇笔记把 ONNX Runtime 和 Triton Inference Server 放在同一张图里理解。它们不是二选一关系，更多时候是上下层关系。

```text
业务服务 / 客户端
  -> Triton Inference Server
      -> ONNX Runtime backend
      -> TensorRT backend
      -> Python backend
      -> PyTorch backend

业务服务
  -> 直接嵌入 ONNX Runtime
```

## 1. 定位差异

| 维度 | ONNX Runtime | Triton Inference Server |
| --- | --- | --- |
| 本质 | 推理运行时 / 执行库 | 推理服务框架 / 模型服务器 |
| 输入 | ONNX 模型 | 模型仓库中的多种模型格式 |
| 部署方式 | 嵌入应用进程 | 独立 server 进程或容器 |
| 调用方式 | 语言 API | HTTP/gRPC API |
| 重点能力 | 图优化、EP 硬件加速、跨平台执行 | 模型管理、动态批处理、多后端、metrics、ensemble |
| 适合场景 | 单模型、端侧、嵌入式服务、强业务定制 | 多模型在线服务、GPU 集群、统一推理平台 |

## 2. 什么时候直接用 ONNX Runtime

适合：

- 只有一个或少量模型。
- 推理逻辑和业务逻辑高度耦合。
- 需要部署到端侧、桌面端、嵌入式环境。
- 想减少服务层复杂度。
- 需要在 C++、C#、Java、Python 程序内部直接调用。

典型结构：

```text
API service
  -> preprocess
  -> onnxruntime.InferenceSession
  -> postprocess
  -> response
```

优点：

- 简单直接。
- 业务逻辑灵活。
- 不需要额外维护模型服务器。

代价：

- 批处理、版本管理、监控、并发控制要自己实现。
- 多模型场景容易变复杂。

## 3. 什么时候用 Triton

适合：

- 有多个模型需要统一部署。
- GPU 推理请求量大，需要动态批处理。
- 需要 HTTP/gRPC 统一接口。
- 需要模型版本管理、热加载、metrics。
- 需要将预处理、推理、后处理组合成 pipeline。
- 团队希望训练、算法、工程之间有统一模型交付规范。

典型结构：

```text
Client / API gateway
  -> Triton HTTP/gRPC
  -> model repository
  -> backend runtime
```

优点：

- 服务化能力完整。
- GPU 利用率更容易做上去。
- 多模型管理更清晰。

代价：

- 配置和运维复杂度更高。
- 需要理解 model repository、config.pbtxt、batching、instance group。

## 4. 常见组合：Triton + ONNX Runtime

ONNX Runtime 可以作为 Triton 的 backend。此时职责分工是：

- Triton：接请求、排队、动态 batching、选择模型版本、管理模型实例、暴露 metrics。
- ONNX Runtime：加载 ONNX 模型、做图优化、调用 CPU/CUDA/TensorRT/OpenVINO 等 EP 执行。

模型目录示意：

```text
model_repository/
  classifier/
    config.pbtxt
    1/
      model.onnx
```

配置示意：

```protobuf
name: "classifier"
backend: "onnxruntime"
max_batch_size: 16

input [
  {
    name: "input"
    data_type: TYPE_FP32
    dims: [3, 224, 224]
  }
]

output [
  {
    name: "logits"
    data_type: TYPE_FP32
    dims: [1000]
  }
]

dynamic_batching {
  preferred_batch_size: [4, 8, 16]
  max_queue_delay_microseconds: 1000
}
```

## 5. 与 TensorRT 的关系

TensorRT 是 NVIDIA GPU 上的高性能推理优化器和运行时。它常和 ONNX Runtime、Triton 一起出现：

```text
ONNX 模型
  -> TensorRT build
  -> TensorRT engine / plan
  -> Triton TensorRT backend
```

或者：

```text
ONNX Runtime
  -> TensorRT Execution Provider
  -> TensorRT 子图加速
```

选型思路：

- 快速验证：ONNX Runtime CPU/CUDA。
- 服务化：Triton + ONNX Runtime backend。
- NVIDIA GPU 极致性能：TensorRT engine + Triton TensorRT backend。
- 希望少改模型交付流程但吃到部分 TensorRT 优化：ONNX Runtime + TensorRT EP。

## 6. 性能优化优先级

不要一开始就盲目上复杂方案。建议按这个顺序：

1. 跑通正确性：确保预处理、输入 shape、输出解释和训练框架一致。
2. 建立基线：单请求延迟、吞吐、CPU/GPU 利用率、显存占用。
3. 调整 batch：观察 batch size 对吞吐和延迟的影响。
4. 开启图优化或 TensorRT：确认性能收益和精度变化。
5. 调整并发和实例数：避免过度排队或显存浪费。
6. 做量化：只在有明确收益目标时做，并保留精度回归测试。
7. 做服务层优化：连接池、异步 client、请求合并、缓存、限流。

## 7. 选型速查

| 场景 | 建议 |
| --- | --- |
| 本地学习 ONNX 推理 | ONNX Runtime |
| 单模型嵌入业务服务 | ONNX Runtime |
| 多模型统一线上服务 | Triton |
| NVIDIA GPU 高吞吐服务 | Triton + dynamic batching |
| NVIDIA GPU 极致低延迟 | TensorRT，必要时由 Triton 托管 |
| 预处理/后处理复杂 | Triton Python backend 或业务服务内处理 |
| 边缘设备部署 | ONNX Runtime，或设备厂商对应 EP |
| 团队模型平台化 | Triton + 规范化 model repository |

## 8. 学习实验建议

可以按以下小实验学习：

1. 导出一个 PyTorch ResNet 到 ONNX。
2. 用 ONNX Runtime CPU 跑通推理。
3. 改用 CUDA EP，对比延迟。
4. 开启 graph optimization，对比启动时间和推理时间。
5. 把同一个 ONNX 模型放进 Triton model repository。
6. 写 `config.pbtxt`，用 HTTP client 调用。
7. 加 `dynamic_batching`，用并发压测观察吞吐和 p99。
8. 增加 `instance_group.count`，观察显存和吞吐变化。
9. 尝试转 TensorRT plan，再用 Triton TensorRT backend 部署。

## 参考资料

- ONNX Runtime 文档：https://onnxruntime.ai/docs/
- ONNX Runtime Execution Providers：https://onnxruntime.ai/docs/execution-providers/
- ONNX Runtime Graph Optimizations：https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html
- NVIDIA Triton Inference Server 文档：https://docs.nvidia.com/deeplearning/triton-inference-server/
- Triton Model Configuration：https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html
