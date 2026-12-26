"""Multimodal image + metadata model."""
import torch
from torch import nn
import timm


class MetadataEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        return self.network(metadata.float())


class AuraScanModel(nn.Module):
    """Fuse pretrained image features with preprocessed tabular metadata."""

    def __init__(
        self,
        num_metadata_features: int,
        num_classes: int = 7,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        metadata_dim: int = 64,
    ) -> None:
        super().__init__()
        self.image_encoder = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        image_dim = self.image_encoder.num_features
        self.metadata_encoder = MetadataEncoder(num_metadata_features, metadata_dim)
        self.classifier = nn.Sequential(
            nn.Linear(image_dim + metadata_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        image_features = self.image_encoder(image)
        metadata_features = self.metadata_encoder(metadata)
        return self.classifier(torch.cat([image_features, metadata_features], dim=1))
