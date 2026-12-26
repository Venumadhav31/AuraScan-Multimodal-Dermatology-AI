"""Export, validate, quantize, and benchmark AuraScan ONNX models.

Run from the repository root:
    python -m aurascan.onnx_export --checkpoint artifacts/best_model.pth \
        --output artifacts/aurascan.onnx

ONNX dependencies are optional and imported only by the functions that need them.
All outputs are research model scores, not clinical results.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import timm

from .config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    METADATA_FEATURE_DIM,
    NUM_CLASSES,
)
from .model import AuraScanModel


class _LegacyMLP(nn.Module):
    """Original metadata MLP: Linear, BatchNorm, ReLU, Dropout blocks."""
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, width), nn.BatchNorm1d(width), nn.ReLU(inplace=True), nn.Dropout(dropout)])
            previous = width
        self.net = nn.Sequential(*layers)
        self.output_dim = previous
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)

class _LegacyFusionClassifier(nn.Module):
    """Original nested classifier with BatchNorm1d heads."""
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], num_classes: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, width), nn.BatchNorm1d(width), nn.ReLU(inplace=True), nn.Dropout(dropout)])
            previous = width
        layers.append(nn.Linear(previous, num_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)

class _LegacyAuraScanNet(nn.Module):
    """Exact head layout for checkpoints from the original AuraScanNet."""
    def __init__(self, backbone: str, metadata_dim: int, num_classes: int) -> None:
        super().__init__()
        self.image_encoder = timm.create_model(backbone, pretrained=False, num_classes=0, global_pool="avg")
        image_dim = self.image_encoder.num_features
        self.meta_mlp = _LegacyMLP(metadata_dim, (64, 32), dropout=0.3)
        self.classifier = _LegacyFusionClassifier(image_dim + self.meta_mlp.output_dim, (256, 128), num_classes, dropout=0.4)
    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        image_features = self.image_encoder(image)
        metadata_features = self.meta_mlp(metadata)
        return self.classifier(torch.cat((image_features, metadata_features), dim=1))

def _load_checkpoint(checkpoint_path: str | Path, device: torch.device) -> tuple[dict[str, Any], nn.Module]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint must contain a model_state_dict")

    checkpoint_classes = checkpoint.get("class_names", CLASS_NAMES)
    if list(checkpoint_classes) != CLASS_NAMES:
        raise ValueError("Checkpoint class order does not match AuraScan configuration")
    metadata_dim = int(checkpoint.get("num_metadata_features", METADATA_FEATURE_DIM))
    if metadata_dim != METADATA_FEATURE_DIM:
        raise ValueError(
            f"Checkpoint metadata dimension is {metadata_dim}; expected {METADATA_FEATURE_DIM}"
        )
    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    if num_classes != NUM_CLASSES:
        raise ValueError(f"Checkpoint has {num_classes} classes; expected {NUM_CLASSES}")

    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("model_state_dict must be a state dictionary")
    is_legacy = any(
        key.startswith("meta_mlp.net.") or key.startswith("classifier.net.")
        for key in state_dict
    )
    backbone = str(checkpoint.get("backbone", "efficientnet_b3"))
    if is_legacy:
        model: nn.Module = _LegacyAuraScanNet(backbone, metadata_dim, num_classes)
    else:
        model = AuraScanModel(
            backbone=backbone, pretrained=False, meta_input_dim=metadata_dim, num_classes=num_classes
        )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return checkpoint, model


def export_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    opset_version: int = 17,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Export a checkpoint and validate graph structure and runtime parity."""
    if opset_version < 14:
        raise ValueError("opset_version must be 14 or newer")
    if atol < 0 or rtol < 0:
        raise ValueError("Numerical tolerances must be non-negative")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    checkpoint, model = _load_checkpoint(checkpoint_path, device)
    height, width = IMAGE_SIZE
    generator = torch.Generator(device="cpu").manual_seed(42)
    image = torch.randn((1, 3, height, width), generator=generator)
    metadata = torch.randn((1, METADATA_FEATURE_DIM), generator=generator)

    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "Install the optional export dependencies with: pip install onnx onnxruntime"
        ) from exc

    # Use the established TorchScript-based exporter for broad model compatibility.
    torch.onnx.export(
        model,
        (image, metadata),
        str(output),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image", "metadata"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "metadata": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        dynamo=False,
    )

    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    input_names = {item.name for item in session.get_inputs()}
    if not {"image", "metadata"}.issubset(input_names):
        raise RuntimeError(f"Exported graph has unexpected inputs: {sorted(input_names)}")
    outputs = session.get_outputs()
    if not outputs:
        raise RuntimeError("Exported ONNX graph has no outputs")

    with torch.inference_mode():
        torch_logits = model(image, metadata).cpu().numpy()
    onnx_logits = session.run(
        [outputs[0].name],
        {"image": image.numpy(), "metadata": metadata.numpy()},
    )[0]
    if torch_logits.shape != onnx_logits.shape:
        raise RuntimeError(
            f"PyTorch output shape {torch_logits.shape} != ONNX output shape {onnx_logits.shape}"
        )
    max_abs_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    outputs_match = bool(np.allclose(torch_logits, onnx_logits, atol=atol, rtol=rtol))
    if not outputs_match:
        raise RuntimeError(
            f"PyTorch/ONNX outputs exceed tolerance: max_abs_diff={max_abs_diff:.8g}, "
            f"atol={atol}, rtol={rtol}"
        )

    return {
        "onnx_path": str(output),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "backbone": checkpoint.get("backbone", "efficientnet_b3"),
        "class_names": CLASS_NAMES,
        "metadata_features": METADATA_FEATURE_DIM,
        "opset_version": opset_version,
        "max_absolute_logit_difference": max_abs_diff,
        "outputs_match": outputs_match,
        "checkpoint_size_bytes": Path(checkpoint_path).stat().st_size,
        "onnx_size_bytes": output.stat().st_size,
        "validation": "passed",
        "note": "Research export validation only; not clinical validation.",
    }


def quantize_onnx(
    onnx_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Apply dynamic INT8 weight quantization and report measured file sizes."""
    source = Path(onnx_path)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX model not found: {source}")
    destination = (
        Path(output_path)
        if output_path is not None
        else source.with_name(f"{source.stem}_int8{source.suffix}")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise ImportError("Install onnxruntime to use ONNX quantization") from exc

    quantize_dynamic(
        model_input=str(source),
        model_output=str(destination),
        weight_type=QuantType.QInt8,
    )
    original_size = source.stat().st_size
    quantized_size = destination.stat().st_size
    reduction = (1.0 - quantized_size / original_size) * 100.0
    return {
        "onnx_path": str(source),
        "quantized_path": str(destination),
        "original_size_bytes": original_size,
        "quantized_size_bytes": quantized_size,
        "size_reduction_percent": reduction,
        "note": "Quantization quality must be evaluated separately on a held-out dataset.",
    }


def benchmark_onnx(
    onnx_path: str | Path,
    warmup_runs: int = 5,
    measured_runs: int = 30,
) -> dict[str, Any]:
    """Measure single-image CPU ONNX latency; results depend on the host machine."""
    if warmup_runs < 0 or measured_runs < 1:
        raise ValueError("warmup_runs must be >= 0 and measured_runs must be >= 1")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("Install onnxruntime to benchmark ONNX models") from exc

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = {item.name for item in session.get_inputs()}
    if not {"image", "metadata"}.issubset(inputs):
        raise ValueError(f"ONNX model has unexpected inputs: {sorted(inputs)}")
    image = np.zeros((1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1]), dtype=np.float32)
    metadata = np.zeros((1, METADATA_FEATURE_DIM), dtype=np.float32)
    feed = {"image": image, "metadata": metadata}
    output_name = session.get_outputs()[0].name

    for _ in range(warmup_runs):
        session.run([output_name], feed)
    durations_ms = []
    for _ in range(measured_runs):
        start = time.perf_counter()
        session.run([output_name], feed)
        durations_ms.append((time.perf_counter() - start) * 1000.0)

    return {
        "onnx_path": str(onnx_path),
        "provider": "CPUExecutionProvider",
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "mean_latency_ms": statistics.mean(durations_ms),
        "median_latency_ms": statistics.median(durations_ms),
        "p95_latency_ms": float(np.percentile(durations_ms, 95)),
        "note": "Host-specific single-image inference benchmark; not a clinical performance measure.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark AuraScan ONNX model")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pth")
    parser.add_argument("--output", default="artifacts/aurascan.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    report = export_to_onnx(args.checkpoint, args.output, opset_version=args.opset)
    if args.quantize:
        report["quantization"] = quantize_onnx(args.output)
    if args.benchmark:
        report["benchmark"] = benchmark_onnx(args.output)
        if args.quantize:
            report["quantized_benchmark"] = benchmark_onnx(
                report["quantization"]["quantized_path"]
            )
    report_path = Path(args.output).with_suffix(".export_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
