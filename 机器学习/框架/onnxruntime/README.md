# ONNX Runtime 深度学习路线

这组笔记的目标不是“知道 ONNX Runtime 是什么”，而是让你能解释模型结构、读懂执行路径、定位为什么某个节点没有跑到 GPU、为什么图优化改变了模型形态，以及如何围绕推理性能做工程判断。

建议按顺序阅读：

1. [01-onnx-model-format.ipynb](./01-onnx-model-format.ipynb)：ONNX 模型文件内部是什么，`ModelProto`、`GraphProto`、`NodeProto`、`TensorProto` 分别承担什么角色。
2. [02-session-load-and-graph-lifecycle.ipynb](./02-session-load-and-graph-lifecycle.ipynb)：ONNX Runtime 从 `InferenceSession` 创建到 `Initialize()` 期间对图做了什么。
3. [03-execution-provider-partition.ipynb](./03-execution-provider-partition.ipynb)：Execution Provider 如何声明能力、图如何被分区、CPU fallback 和跨 EP copy 节点为什么会出现。
4. [04-kernel-optimization-and-performance.ipynb](./04-kernel-optimization-and-performance.ipynb)：kernel 匹配、图优化层级、线程、I/O Binding、profiling 和性能排查。
5. [05-triton-onnxruntime-joint-deployment.ipynb](./05-triton-onnxruntime-joint-deployment.ipynb)：Triton + ONNX Runtime 联合部署实验，讲清 model repository、ONNX Runtime backend、请求路径、dynamic batching 和吞吐/延迟观察方法。

同名 `.md` 文件作为源稿保留，后续修改内容时可以先改 Markdown，再同步生成 notebook。

## 你最终应该能回答的问题

- 一个 `.onnx` 文件里，权重、节点、输入输出、opset 分别放在哪里？
- initializer 既可以是 graph input，也可以不是，这对模型部署有什么影响？
- ONNX Runtime 为什么要先做 Level1 优化，再做 EP partition，再做 Level2/Level3 优化？
- EP 的 `GetCapability()` 返回的到底是什么？它和 kernel registry 是什么关系？
- provider 顺序为什么影响最终图分配？
- 为什么配置了 `CUDAExecutionProvider`，仍然可能有节点跑在 CPU 上？
- 跨 EP 的 `MemcpyToHost`、`MemcpyFromHost` 是谁插入的？它们为什么会拖慢推理？
- `session.run()`、I/O Binding、allocator、thread pool 分别影响哪些性能维度？
- Triton model repository、ONNX Runtime backend 和 ORT `InferenceSession` 的边界在哪里？
- dynamic batching 为什么可能提高吞吐但拉高 p95/p99？

## 本地源码参考

这些笔记主要参考你本地仓库：

- `C:\Users\10633\CLionProjects\onnxruntime\docs`
- `C:\Users\10633\CLionProjects\onnxruntime\include\onnxruntime\core\framework\execution_provider.h`
- `C:\Users\10633\CLionProjects\onnxruntime\include\onnxruntime\core\framework\kernel_registry.h`
- `C:\Users\10633\CLionProjects\onnxruntime\onnxruntime\core\framework\graph_partitioner.cc`
- `C:\Users\10633\CLionProjects\onnxruntime\onnxruntime\core\session\inference_session.cc`
- `C:\Users\10633\CLionProjects\onnxruntime\onnxruntime\core\optimizer`
