"""EfficientNet + metadata late-fusion model for AuraScan research.

Outputs are uncalibrated class logits, not diagnoses or clinical recommendations.
"""

from __future__ import annotations

import torch
from torch import nn
import timm

from .config import METADATA_FEATURE_DIM, NUM_CLASSES


class MetadataEncoder(nn.Module):
    """Encode the age/sex/localization feature vector."""

    def __init__(
        self,
        input_dim: int = METADATA_FEATURE_DIM,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if input_dim != METADATA_FEATURE_DIM:
            raise ValueError(
                f"Expected {METADATA_FEATURE_DIM} metadata features, got {input_dim}"
            )
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend(
                [nn.Linear(previous, width), nn.LayerNorm(width), nn.ReLU(inplace=True),
                 nn.Dropout(dropout)]
            )
            previous = width
        self.network = nn.Sequential(*layers)
        self.output_dim = previous

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        if metadata.ndim != 2 or metadata.shape[1] != METADATA_FEATURE_DIM:
            raise ValueError(
                f"metadata must have shape (batch, {METADATA_FEATURE_DIM}); "
                f"received {tuple(metadata.shape)}"
            )
        return self.network(metadata.float())


class AuraScanModel(nn.Module):
    """Fuse EfficientNet image features with structured metadata features.

    The constructor retains the parameter names from the user's AuraScanNet
    implementation and accepts num_metadata_features as a compatibility alias.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b3",
        pretrained: bool = True,
        meta_input_dim: int = METADATA_FEATURE_DIM,
        meta_hidden_dims: tuple[int, ...] = (64, 32),
        fusion_hidden_dims: tuple[int, ...] = (256, 128),
        num_classes: int = NUM_CLASSES,
        dropout_rate: float = 0.4,
        *,
        num_metadata_features: int | None = None,
    ) -> None:
        super().__init__()
        if num_metadata_features is not None:
            meta_input_dim = num_metadata_features
        if meta_input_dim != METADATA_FEATURE_DIM:
            raise ValueError(
                f"meta_input_dim must be {METADATA_FEATURE_DIM}, got {meta_input_dim}"
            )
        if num_classes != NUM_CLASSES:
            raise ValueError(f"num_classes must be {NUM_CLASSES}, got {num_classes}")

        self.image_encoder = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        image_dim = self.image_encoder.num_features
        self.meta_mlp = MetadataEncoder(
            input_dim=meta_input_dim,
            hidden_dims=meta_hidden_dims,
            dropout=dropout_rate * 0.75,
        )

        layers: list[nn.Module] = []
        previous = image_dim + self.meta_mlp.output_dim
        for width in fusion_hidden_dims:
            layers.extend(
                [nn.Linear(previous, width), nn.LayerNorm(width), nn.ReLU(inplace=True),
                 nn.Dropout(dropout_rate)]
            )
            previous = width
        layers.append(nn.Linear(previous, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image must have shape (batch, 3, height, width)")
        if image.shape[0] != metadata.shape[0]:
            raise ValueError("image and metadata batch sizes must match")
        image_features = self.image_encoder(image)
        metadata_features = self.meta_mlp(metadata)
        fused = torch.cat((image_features, metadata_features), dim=1)
        return self.classifier(fused)

    def get_image_features(self, image: torch.Tensor) -> torch.Tensor:
        """Return backbone features for research visualisation utilities."""
        return self.image_encoder(image)

    def freeze_backbone(self) -> None:
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = True

    def count_parameters(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters()
            if parameter.requires_grad
        )
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


AuraScanNet = AuraScanModel
