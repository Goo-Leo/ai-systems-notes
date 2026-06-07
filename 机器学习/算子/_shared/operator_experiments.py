from __future__ import annotations

import importlib.util
import random
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_ROOT = REPOSITORY_ROOT / ".artifacts" / "operators"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _can_import(module_name: str) -> bool:
    if importlib.util.find_spec(module_name) is None:
        return False
    try:
        __import__(module_name)
    except Exception:
        return False
    return True


def capabilities() -> dict[str, object]:
    return {
        "torch": True,
        "onnx": _can_import("onnx"),
        "onnxruntime": _can_import("onnxruntime"),
        "onnxscript": _can_import("onnxscript"),
        "torchvision": _can_import("torchvision"),
        "cuda": torch.cuda.is_available(),
    }


def artifact_path(name: str) -> Path:
    path = ARTIFACT_ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def compare_outputs(reference: Any, actual: Any) -> dict[str, float]:
    reference_array = np.asarray(reference, dtype=np.float64)
    actual_array = np.asarray(actual, dtype=np.float64)
    absolute_error = np.abs(reference_array - actual_array)
    denominator = np.maximum(np.abs(reference_array), 1e-12)
    relative_error = absolute_error / denominator
    return {
        "max_abs_error": float(absolute_error.max(initial=0.0)),
        "mean_abs_error": float(absolute_error.mean()) if absolute_error.size else 0.0,
        "max_rel_error": float(relative_error.max(initial=0.0)),
    }


def benchmark(
    fn: Callable[[], Any],
    warmup: int = 5,
    iterations: int = 20,
) -> dict[str, float]:
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if iterations <= 0:
        raise ValueError("iterations must be positive")

    for _ in range(warmup):
        fn()

    timings = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - start) * 1000.0)

    return {
        "mean_ms": float(np.mean(timings)),
        "min_ms": float(np.min(timings)),
        "max_ms": float(np.max(timings)),
        "iterations": iterations,
    }


def export_torch_model(
    model: torch.nn.Module,
    args: Sequence[torch.Tensor],
    output_path: str | Path,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    opset_version: int = 18,
    dynamic_shapes: Mapping[str, Any] | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()

    export_kwargs: dict[str, Any] = {
        "input_names": list(input_names),
        "output_names": list(output_names),
        "opset_version": opset_version,
        "do_constant_folding": True,
    }

    if _can_import("onnxscript"):
        try:
            torch.onnx.export(
                model,
                tuple(args),
                str(output_path),
                dynamo=True,
                dynamic_shapes=dynamic_shapes,
                **export_kwargs,
            )
            return output_path
        except Exception:
            pass

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The feature will be removed.*",
            category=DeprecationWarning,
        )
        torch.onnx.export(
            model,
            tuple(args),
            str(output_path),
            dynamo=False,
            **export_kwargs,
        )
    return output_path


def onnx_node_types(model_path: str | Path) -> list[str]:
    import onnx

    model = onnx.load(str(model_path))
    return [node.op_type for node in model.graph.node]


def run_ort(
    model_path: str | Path,
    feeds: Mapping[str, np.ndarray],
) -> list[np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    normalized_feeds = {
        name: np.asarray(value)
        for name, value in feeds.items()
    }
    return session.run(None, normalized_feeds)
