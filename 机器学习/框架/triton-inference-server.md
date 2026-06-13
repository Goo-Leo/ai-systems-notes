# Triton Inference Server 学习笔记

Triton Inference Server 是 NVIDIA 开源的模型推理服务框架。它不只是“跑一个模型”，而是把多个模型、多个后端、多个版本统一托管成 HTTP/gRPC 服务，并提供动态批处理、并发实例、模型热加载、metrics、ensemble pipeline 等工程能力。

## 1. Triton 解决什么问题

如果只是在 Python 程序里调用一次模型，ONNX Runtime 或 PyTorch 就够了。但线上服务通常需要：

- 多模型统一服务。
- 模型版本管理和回滚。
- HTTP/gRPC 标准接口。
- GPU 请求合 batch，提高吞吐。
- 多实例并发执行。
- Prometheus metrics、健康检查、模型状态查询。
- 预处理、模型、后处理流水线。

Triton 的典型位置：

```text
业务客户端
  -> HTTP/gRPC 请求
  -> Triton Inference Server
  -> 调度器 / 动态批处理 / 模型实例
  -> TensorRT / ONNX Runtime / PyTorch / Python backend
  -> 返回结果
```

## 2. 模型仓库

Triton 的核心组织方式是 model repository。一个模型目录通常长这样：

```text
model_repository/
  resnet50/
    config.pbtxt
    1/
      model.onnx
    2/
      model.onnx
```

关键点：

- `resnet50` 是模型名。
- `1`、`2` 是模型版本号，Triton 默认加载最新版本。
- `config.pbtxt` 描述模型输入、输出、backend、batch、实例数、调度策略等。
- 一个 Triton server 可以同时加载多个模型目录。

## 3. config.pbtxt

最小配置通常包括：

```protobuf
name: "resnet50"
backend: "onnxruntime"
max_batch_size: 8

input [
  {
    name: "input"
    data_type: TYPE_FP32
    dims: [3, 224, 224]
  }
]

output [
  {
    name: "output"
    data_type: TYPE_FP32
    dims: [1000]
  }
]
```

`max_batch_size` 的含义很重要：

- `max_batch_size: 0`：模型不支持 Triton 层面的 batch。
- `max_batch_size: N`：模型的第 0 维是 batch 维，Triton 可以把多个请求合成一个 batch，最大到 N。

`dims` 通常不包含 batch 维。例如输入真实 shape 是 `[B, 3, 224, 224]`，配置里写 `[3, 224, 224]`。

## 4. Backend

Triton 通过 backend 支持不同模型执行方式：

| Backend | 文件形态 | 典型用途 |
| --- | --- | --- |
| TensorRT | `.plan` | NVIDIA GPU 上极致性能 |
| ONNX Runtime | `.onnx` | ONNX 模型通用部署 |
| PyTorch | TorchScript | 保留 PyTorch 模型部署路径 |
| TensorFlow | SavedModel / GraphDef | TensorFlow 模型部署 |
| Python backend | `model.py` | 预处理、后处理、自定义逻辑 |
| DALI backend | DALI pipeline | 图像/视频预处理 |

常见组合是：ONNX Runtime backend 先跑通，再对性能关键模型转 TensorRT plan。

## 5. 调度与批处理

### Default scheduler

如果不配置 dynamic batching、sequence batching 或 ensemble，Triton 使用默认调度器，把请求分发给可用模型实例。

### Dynamic batching

动态批处理是 Triton 最重要的能力之一。它把短时间内到达的多个独立请求合成一个 batch，让 GPU 一次执行更多样本。

示例：

```protobuf
dynamic_batching {
  preferred_batch_size: [4, 8]
  max_queue_delay_microseconds: 1000
}
```

含义：

- 优先组成 batch size 4 或 8。
- 最多等待 1000 微秒，让后续请求加入 batch。
- 延迟敏感业务要谨慎设置等待时间。

动态批处理适合 stateless 模型，例如分类、检测、embedding、一般 Transformer 推理。它不适合必须保持请求顺序和状态的流式会话模型。

### Sequence batching

Sequence batching 用于 stateful 模型。它能保证同一个 sequence 的请求被路由到同一个模型实例，例如有跨请求状态的 RNN 或流式模型。

### Instance group

`instance_group` 控制模型实例数量和运行设备：

```protobuf
instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [0]
  }
]
```

这表示在 GPU 0 上启动两个模型实例。实例数并不是越多越好，要通过压测观察 GPU 利用率、显存占用、排队延迟和吞吐。

## 6. Ensemble

Ensemble model 用来把多个模型或 backend 串成一个 pipeline。例如：

```text
输入图片
  -> Python backend 预处理
  -> ONNX Runtime / TensorRT 模型推理
  -> Python backend 后处理
  -> 输出业务结果
```

Ensemble 的好处是客户端只看到一个模型接口，服务端内部完成多阶段流水线。需要注意的是：ensemble 本身不执行计算，它负责张量在多个 step 之间的连接和调度。

## 7. 启动与调用

Docker 启动示例：

```powershell
docker run --rm --gpus all `
  -p 8000:8000 `
  -p 8001:8001 `
  -p 8002:8002 `
  -v C:\path\to\model_repository:/models `
  nvcr.io/nvidia/tritonserver:<version>-py3 `
  tritonserver --model-repository=/models
```

端口含义：

- `8000`：HTTP endpoint。
- `8001`：gRPC endpoint。
- `8002`：metrics endpoint。

Python client 调用示意：

```python
import numpy as np
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient(url="localhost:8000")

x = np.random.randn(1, 3, 224, 224).astype(np.float32)
inp = httpclient.InferInput("input", x.shape, "FP32")
inp.set_data_from_numpy(x)

out = httpclient.InferRequestedOutput("output")
result = client.infer("resnet50", inputs=[inp], outputs=[out])
y = result.as_numpy("output")
```

## 8. 生产调优清单

### 延迟

- 首次请求慢：配置 model warmup。
- p99 高：检查 dynamic batching 的 queue delay、实例数、上游并发。
- CPU/GPU 拷贝多：检查预处理/后处理位置和 tensor 格式。

### 吞吐

- GPU 利用率低：尝试 dynamic batching、增大 batch、增加并发。
- GPU 利用率高但吞吐不上升：可能是显存带宽、预处理、后处理或网络瓶颈。
- 单实例吃不满 GPU：增加 `instance_group.count`。

### 可运维性

- 使用 health endpoint 做存活和就绪检查。
- 使用 metrics endpoint 接 Prometheus。
- 明确 model control mode：全部自动加载、显式加载，或轮询加载。
- 对关键模型配置 version policy，避免误加载错误版本。

## 9. 常见坑

| 问题 | 解释 |
| --- | --- |
| `dims` 写错 batch 维 | `max_batch_size > 0` 时，配置中的 `dims` 不写 batch 维 |
| dynamic batching 没生效 | `max_batch_size` 为 0、模型 shape 不支持 batch、并发不够、没有配置 batching |
| 吞吐升了但延迟变差 | 合 batch 需要等待，队列延迟会影响 p95/p99 |
| Python backend 太慢 | Python 逻辑可能成为瓶颈，尽量向向量化、DALI、C++ 或模型内融合迁移 |
| 版本切换不符合预期 | 默认 version policy 是最新版本，目录数字越大越新 |
| 显存突然变高 | 多实例、TensorRT engine、多个模型版本同时加载都会占显存 |

## 10. 学习重点

1. 会组织 model repository。
2. 会写 `config.pbtxt`，尤其是 input/output、`max_batch_size`、backend。
3. 会用 HTTP/gRPC client 跑通请求。
4. 会配置 dynamic batching，并用压测观察吞吐和延迟变化。
5. 会配置 instance group，理解实例数和 GPU 资源的关系。
6. 会用 ensemble 串起预处理、推理、后处理。
7. 会读取 metrics，定位队列、执行、拷贝、模型实例等瓶颈。

## 参考资料

- NVIDIA Triton Inference Server 文档：https://docs.nvidia.com/deeplearning/triton-inference-server/
- Triton Model Configuration：https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html
- Triton Models and Schedulers：https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/models_and_schedulers.html
- Triton GitHub：https://github.com/triton-inference-server/server
