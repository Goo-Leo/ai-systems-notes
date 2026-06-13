# 推理框架学习路线

推理框架解决的是“训练好的模型如何稳定、高效、可观测地跑在线上或端侧”的问题。学习时可以把它拆成四层：

1. 模型表示：模型以什么格式保存，例如 ONNX、TensorRT engine、TorchScript、TensorFlow SavedModel。
2. 执行引擎：谁负责图优化、算子调度、硬件加速，例如 ONNX Runtime、TensorRT、OpenVINO。
3. 服务框架：谁负责 HTTP/gRPC 接口、模型仓库、版本管理、批处理、并发、监控，例如 Triton Inference Server。
4. 工程闭环：压测、量化、灰度、回滚、监控、A/B 测试、资源隔离。

## 推荐学习顺序

1. 先学 ONNX Runtime：理解 ONNX 模型结构、Session 初始化、图优化、Execution Provider 分区、kernel 匹配和性能排查。
2. 再学 Triton Inference Server：理解模型服务化、动态批处理、多模型、多版本、ensemble pipeline。
3. 最后把两者串起来：用 Triton 的 ONNX Runtime backend 托管 ONNX 模型，再按吞吐、延迟、资源利用率做调优。

## 本目录内容

- [onnxruntime/README.md](./onnxruntime/README.md)：ONNX Runtime 章节式 notebook 深度笔记，从 ONNX 模型结构讲到 EP 分区和性能工程。
- [triton-inference-server.md](./triton-inference-server.md)：Triton 的模型仓库、配置、调度、批处理、后端和部署思路。
- [inference-framework-comparison.md](./inference-framework-comparison.md)：ONNX Runtime 与 Triton 的定位差异、组合方式和选型建议。

## 一句话定位

- ONNX Runtime 更像“模型执行库”：嵌入你的 Python、C++、C#、Java 服务或端侧程序里，负责把 ONNX 模型跑快。
- Triton Inference Server 更像“模型服务平台”：作为独立服务运行，统一托管多个模型、多个后端和多个版本。

## 常见工程问题

| 问题 | 更相关的组件 |
| --- | --- |
| 我有一个 ONNX 文件，想在 Python/C++ 程序里直接推理 | ONNX Runtime |
| 我有很多模型，想统一用 HTTP/gRPC 服务出去 | Triton |
| 我想让请求自动合 batch，提高 GPU 吞吐 | Triton dynamic batching |
| 我想使用 CUDA、TensorRT、DirectML、OpenVINO 等硬件加速 | ONNX Runtime Execution Provider |
| 我想把预处理、模型、后处理串成一个服务流水线 | Triton ensemble 或 Python backend |
| 我想减少模型启动时的图优化开销 | ONNX Runtime offline optimized model / Triton model warmup |

## 官方文档入口

- NVIDIA Triton Inference Server 文档：https://docs.nvidia.com/deeplearning/triton-inference-server/
- Triton GitHub：https://github.com/triton-inference-server/server
- ONNX Runtime 文档：https://onnxruntime.ai/docs/
- ONNX Runtime GitHub：https://github.com/microsoft/onnxruntime
