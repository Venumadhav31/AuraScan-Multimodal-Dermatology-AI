"""Grad-CAM model-attention visualisation for AuraScan research.

The heatmap visualises spatial activations associated with a model score. It is
not a clinical explanation, evidence of lesion pathology, or a diagnosis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class AuraScanGradCAM:
    """Generate a Grad-CAM heatmap for one image and its metadata.

    The default target is the final feature block at
    model.image_encoder.blocks[-1] (the AuraScan EfficientNet-B3 layout).
    A different convolutional module can be supplied through target_layer.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device | str | None = None,
        target_layer: torch.nn.Module | None = None,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.model = model
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        self.model.eval()

        if target_layer is None:
            try:
                target_layer = self.model.image_encoder.blocks[-1]
            except (AttributeError, IndexError, TypeError) as exc:
                raise ValueError(
                    "Could not find model.image_encoder.blocks[-1]; "
                    "pass target_layer explicitly."
                ) from exc

        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self._hook_handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output) -> None:
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise RuntimeError(
                "Grad-CAM target layer must return a 4D tensor (B, C, H, W)."
            )
        self._activations = output.detach()
        self._gradients = None
        if output.requires_grad:
            output.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient: torch.Tensor) -> None:
        self._gradients = gradient.detach()

    def close(self) -> None:
        """Remove the forward hook. Safe to call more than once."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __enter__(self) -> "AuraScanGradCAM":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def generate(
        self,
        image_tensor: torch.Tensor,
        metadata_tensor: torch.Tensor,
        target_class: int | None = None,
        alpha: float = 0.4,
    ) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """Return (overlay_rgb, heatmap, target_index, probabilities).

        image_tensor must be a normalised (1, 3, H, W) tensor and
        metadata_tensor must be (1, metadata_features). The returned heatmap
        is float32 in [0, 1], resized to the input image dimensions.
        """
        if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
            raise ValueError("image_tensor must have shape (1, 3, height, width)")
        if image_tensor.shape[1] != 3:
            raise ValueError("image_tensor must contain 3 RGB channels")
        if metadata_tensor.ndim != 2 or metadata_tensor.shape[0] != 1:
            raise ValueError("metadata_tensor must have shape (1, metadata_features)")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")

        image = image_tensor.detach().to(self.device).requires_grad_(True)
        metadata = metadata_tensor.detach().to(self.device)
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        with torch.enable_grad():
            logits = self.model(image, metadata)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise RuntimeError("model must return logits with shape (1, classes)")
            probabilities = F.softmax(logits.detach(), dim=1)[0]
            selected_class = (
                int(logits.argmax(dim=1).item())
                if target_class is None
                else int(target_class)
            )
            if not 0 <= selected_class < logits.shape[1]:
                raise ValueError(
                    f"target_class must be in [0, {logits.shape[1] - 1}]"
                )
            if self._activations is None:
                raise RuntimeError("The selected Grad-CAM layer was not executed.")
            logits[0, selected_class].backward()

        if self._gradients is None:
            raise RuntimeError(
                "Gradients were not captured; ensure the target layer contributes "
                "to the selected model output."
            )

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam.detach().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        mean = self._mean.to(image.device)
        std = self._std.to(image.device)
        display_image = (image * std + mean).clamp(0, 1)[0]
        display_image = display_image.detach().permute(1, 2, 0).cpu().numpy()
        heatmap_rgb = matplotlib.colormaps["jet"](cam)[..., :3].astype(np.float32)
        overlay = np.clip(
            (1.0 - alpha) * display_image + alpha * heatmap_rgb, 0.0, 1.0
        )
        return (
            np.round(overlay * 255).astype(np.uint8),
            cam,
            selected_class,
            probabilities.cpu().numpy(),
        )

    def save_visualization(
        self,
        original_pil: Image.Image,
        image_tensor: torch.Tensor,
        metadata_tensor: torch.Tensor,
        class_names: Sequence[str],
        save_path: str | Path,
    ) -> None:
        """Save an input / heatmap / overlay figure for research inspection."""
        overlay, cam, predicted_class, probabilities = self.generate(
            image_tensor, metadata_tensor
        )
        if len(class_names) != len(probabilities):
            raise ValueError("class_names length must match model output classes")

        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        fig.suptitle(
            "AuraScan — Model-attention visualisation (Grad-CAM)", fontsize=13
        )
        axes[0].imshow(original_pil.convert("RGB"))
        axes[0].set_title("Input image")
        axes[0].axis("off")
        heatmap_plot = axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title("Model-attention heatmap")
        axes[1].axis("off")
        fig.colorbar(heatmap_plot, ax=axes[1], fraction=0.046, pad=0.04)
        axes[2].imshow(overlay)
        axes[2].set_title(
            f"Model output: {class_names[predicted_class]}\\n"
            "Scores are uncalibrated"
        )
        axes[2].axis("off")
        fig.text(
            0.5, 0.02,
            "Research visualisation only — not a diagnosis or clinical evidence.",
            ha="center", fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 0.92))
        destination = Path(save_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=150, bbox_inches="tight")
        plt.close(fig)
