import numpy as np
import pytest
import torch
from torch import nn

from aurascan.gradcam import AuraScanGradCAM


class TinyImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 12, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, image):
        features = self.blocks(image)
        return torch.nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)


class TinyMultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_encoder = TinyImageEncoder()
        self.metadata_layer = nn.Linear(5, 4)
        self.classifier = nn.Linear(16, 7)

    def forward(self, image, metadata):
        image_features = self.image_encoder(image)
        metadata_features = self.metadata_layer(metadata)
        return self.classifier(
            torch.cat((image_features, metadata_features), dim=1)
        )


def make_inputs(height=48, width=64):
    image = torch.randn(1, 3, height, width)
    metadata = torch.randn(1, 5)
    return image, metadata


def test_gradcam_supports_single_image_and_uses_input_dimensions():
    model = TinyMultimodalModel()
    image, metadata = make_inputs(height=51, width=67)

    with AuraScanGradCAM(model, device="cpu") as explainer:
        overlay, heatmap, class_index, probabilities = explainer.generate(
            image, metadata
        )

    assert overlay.shape == (51, 67, 3)
    assert overlay.dtype == np.uint8
    assert heatmap.shape == (51, 67)
    assert heatmap.dtype == np.float32
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0
    assert 0 <= class_index < 7
    assert probabilities.shape == (7,)
    assert np.isclose(probabilities.sum(), 1.0)


def test_gradcam_accepts_explicit_target_class():
    model = TinyMultimodalModel()
    image, metadata = make_inputs()

    with AuraScanGradCAM(model, device="cpu") as explainer:
        _, _, class_index, _ = explainer.generate(
            image, metadata, target_class=3, alpha=0.25
        )

    assert class_index == 3


def test_gradcam_rejects_invalid_batch_and_target():
    model = TinyMultimodalModel()
    image, metadata = make_inputs()

    with AuraScanGradCAM(model, device="cpu") as explainer:
        with pytest.raises(ValueError, match="shape"):
            explainer.generate(image.repeat(2, 1, 1, 1), metadata)
        with pytest.raises(ValueError, match="target_class"):
            explainer.generate(image, metadata, target_class=7)


def test_gradcam_close_is_idempotent():
    model = TinyMultimodalModel()
    explainer = AuraScanGradCAM(model, device="cpu")
    explainer.close()
    explainer.close()
