"""Dataset utilities for HAM10000-style image + metadata records.

Review the source dataset documentation and adapt image paths before training.
Never use this scaffold as a clinical diagnostic system.
"""
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class SkinLesionDataset(Dataset):
    """Load dermoscopic images and associated tabular metadata."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dirs: Iterable[str | Path],
        image_column: str = "image_id",
        label_column: str = "dx",
        metadata_columns: tuple[str, ...] = ("age", "sex", "localization"),
        transform=None,
        label_to_index: dict[str, int] | None = None,
    ) -> None:
        self.frame = dataframe.reset_index(drop=True).copy()
        self.image_dirs = [Path(p) for p in image_dirs]
        self.image_column = image_column
        self.label_column = label_column
        self.metadata_columns = list(metadata_columns)
        self.transform = transform
        classes = sorted(self.frame[label_column].dropna().unique().tolist())
        self.label_to_index = label_to_index or {name: i for i, name in enumerate(classes)}

    def __len__(self) -> int:
        return len(self.frame)

    def _find_image(self, image_id: str) -> Path:
        for directory in self.image_dirs:
            for suffix in (".jpg", ".jpeg", ".png"):
                candidate = directory / f"{image_id}{suffix}"
                if candidate.exists():
                    return candidate
        raise FileNotFoundError(f"No image found for image_id={image_id!r}")

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_path = self._find_image(str(row[self.image_column]))
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        metadata = row[self.metadata_columns].copy()
        # Numeric encoding/imputation must be fitted on training data only.
        return {
            "image": image,
            "metadata": metadata,
            "label": self.label_to_index[str(row[self.label_column])],
            "image_id": str(row[self.image_column]),
        }


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Read metadata without silently dropping records."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")
    return pd.read_csv(path)
