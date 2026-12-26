"""Unit tests for ONNX export utilities without optional ONNX packages."""
from pathlib import Path

import pytest

from aurascan.onnx_export import benchmark_onnx, export_to_onnx, quantize_onnx


def test_export_rejects_unsupported_opset_before_loading_checkpoint(tmp_path: Path):
    with pytest.raises(ValueError, match="14 or newer"):
        export_to_onnx(tmp_path / "missing.pth", tmp_path / "model.onnx", opset_version=13)


def test_export_rejects_negative_tolerance(tmp_path: Path):
    with pytest.raises(ValueError, match="non-negative"):
        export_to_onnx(tmp_path / "missing.pth", tmp_path / "model.onnx", atol=-1e-5)


def test_quantize_rejects_missing_source_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        quantize_onnx(tmp_path / "missing.onnx")


def test_benchmark_requires_at_least_one_measurement(tmp_path: Path):
    with pytest.raises(ValueError, match="measured_runs"):
        benchmark_onnx(tmp_path / "missing.onnx", measured_runs=0)


def test_benchmark_rejects_negative_warmup_count(tmp_path: Path):
    with pytest.raises(ValueError, match="warmup_runs"):
        benchmark_onnx(tmp_path / "missing.onnx", warmup_runs=-1)
