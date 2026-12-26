"""Single-image PyTorch and ONNX inference for AuraScan research.

Outputs are model-predicted HAM10000 categories and uncalibrated scores.
This module does not provide diagnoses, triage, or referral recommendations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    METADATA_FEATURE_DIM,
    NUM_CLASSES,
)
from .data import encode_metadata
from .model import AuraScanModel


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a normalized float tensor of shape (1, 3, H, W)."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    rgb = image.convert("RGB").resize(
        (IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.Resampling.BILINEAR
    )
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def preprocess_metadata(
    age: float | int | None,
    sex: str | None,
    localization: str | None,
) -> torch.Tensor:
    """Encode metadata using the same 19-feature encoder as training."""
    encoded = encode_metadata(age, sex, localization)
    if encoded.shape != (METADATA_FEATURE_DIM,):
        raise RuntimeError(
            f"Metadata encoder returned {encoded.shape}; "
            f"expected ({METADATA_FEATURE_DIM},)"
        )
    return torch.from_numpy(encoded).unsqueeze(0).float()


def _probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax for a single row of model logits."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim == 2:
        if values.shape[0] != 1:
            raise ValueError("Only single-image inference is supported")
        values = values[0]
    if values.ndim != 1 or values.shape[0] != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} class logits, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Model logits contain non-finite values")
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return (exp_values / exp_values.sum()).astype(np.float32)


def _format_prediction(logits: np.ndarray) -> dict[str, Any]:
    probabilities = _probabilities_from_logits(logits)
    predicted_index = int(np.argmax(probabilities))
    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "predicted_index": predicted_index,
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            name: float(probability)
            for name, probability in zip(CLASS_NAMES, probabilities)
        },
        "score_interpretation": "uncalibrated model score; research use only",
    }


def _validate_inputs(image_tensor: torch.Tensor, metadata_tensor: torch.Tensor) -> None:
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1 or image_tensor.shape[1] != 3:
        raise ValueError("image_tensor must have shape (1, 3, height, width)")
    if metadata_tensor.shape != (1, METADATA_FEATURE_DIM):
        raise ValueError(
            f"metadata_tensor must have shape (1, {METADATA_FEATURE_DIM})"
        )


class PyTorchPredictor:
    """Load a trained AuraScan checkpoint for prediction and optional Grad-CAM."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "auto",
        enable_gradcam: bool = True,
    ) -> None:
        self.device = self._select_device(device)
        checkpoint = torch.load(
            Path(checkpoint_path), map_location=self.device, weights_only=True
        )
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint must contain model_state_dict")

        backbone = checkpoint.get("backbone", "efficientnet_b3")
        checkpoint_classes = checkpoint.get("class_names", CLASS_NAMES)
        if list(checkpoint_classes) != CLASS_NAMES:
            raise ValueError(
                "Checkpoint class order does not match aurascan.config.CLASS_NAMES"
            )
        metadata_dim = int(
            checkpoint.get("num_metadata_features", METADATA_FEATURE_DIM)
        )
        if metadata_dim != METADATA_FEATURE_DIM:
            raise ValueError(
                f"Checkpoint metadata dimension is {metadata_dim}; "
                f"expected {METADATA_FEATURE_DIM}"
            )

        self.model = AuraScanModel(
            backbone=backbone, pretrained=False, meta_input_dim=metadata_dim
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.gradcam = None
        if enable_gradcam:
            from .gradcam import AuraScanGradCAM
            self.gradcam = AuraScanGradCAM(self.model, device=self.device)

    @staticmethod
    def _select_device(device: str | torch.device) -> torch.device:
        if str(device) == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        selected = torch.device(device)
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return selected

    @torch.inference_mode()
    def predict(
        self, image_tensor: torch.Tensor, metadata_tensor: torch.Tensor
    ) -> dict[str, Any]:
        _validate_inputs(image_tensor, metadata_tensor)
        logits = self.model(
            image_tensor.to(self.device, dtype=torch.float32),
            metadata_tensor.to(self.device, dtype=torch.float32),
        )
        return _format_prediction(logits.detach().cpu().numpy())

    def predict_with_gradcam(
        self, image: Image.Image, metadata_tensor: torch.Tensor
    ) -> dict[str, Any]:
        if self.gradcam is None:
            raise RuntimeError("Grad-CAM was disabled when this predictor was created")
        image_tensor = preprocess_image(image)
        result = self.predict(image_tensor, metadata_tensor)
        overlay, heatmap, _, _ = self.gradcam.generate(image_tensor, metadata_tensor)
        result["gradcam_overlay"] = overlay
        result["gradcam_heatmap"] = heatmap
        return result

    def close(self) -> None:
        if self.gradcam is not None:
            self.gradcam.close()
            self.gradcam = None

    def __enter__(self) -> "PyTorchPredictor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class ONNXPredictor:
    """Run a compatible AuraScan ONNX graph using ONNX Runtime.

    ONNX Runtime is imported lazily so PyTorch-only workflows do not require it.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        providers: list[str] | None = None,
        session: Any | None = None,
    ) -> None:
        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ImportError(
                    "Install onnxruntime or onnxruntime-gpu to use ONNXPredictor"
                ) from exc
            available = ort.get_available_providers()
            requested = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
            selected = [provider for provider in requested if provider in available]
            if not selected:
                selected = ["CPUExecutionProvider"]
            session = ort.InferenceSession(str(onnx_path), providers=selected)

        self.session = session
        inputs = {item.name for item in self.session.get_inputs()}
        if not {"image", "metadata"}.issubset(inputs):
            raise ValueError(
                "ONNX model must expose inputs named 'image' and 'metadata'; "
                f"found {sorted(inputs)}"
            )
        outputs = self.session.get_outputs()
        if not outputs:
            raise ValueError("ONNX model has no outputs")
        self.image_input_name = "image"
        self.metadata_input_name = "metadata"
        self.output_name = outputs[0].name

    def predict(
        self, image_tensor: torch.Tensor, metadata_tensor: torch.Tensor
    ) -> dict[str, Any]:
        _validate_inputs(image_tensor, metadata_tensor)
        image_array = (
            image_tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        )
        metadata_array = (
            metadata_tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        )
        outputs = self.session.run(
            [self.output_name],
            {
                self.image_input_name: image_array,
                self.metadata_input_name: metadata_array,
            },
        )
        return _format_prediction(outputs[0])
