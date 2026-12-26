"""HAM10000 image/metadata loading and leakage-aware splitting utilities.

All images belonging to the same lesion_id are kept in a single split.
This module does not make clinical decisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit

from .config import (
    HAM10000_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LOCALIZATION_ENCODING,
    METADATA_FEATURE_DIM,
    SEX_ENCODING,
)


def encode_metadata(age: object, sex: object, localization: object) -> np.ndarray:
    """Encode age, sex and anatomical location into a stable 19-value vector.

    Missing age is represented by 0.5 (the midpoint of the 0-100 scale);
    unknown categorical values use their explicit unknown bucket.
    """
    try:
        numeric_age = float(age)
        age_value = float(np.clip(numeric_age, 0.0, 100.0) / 100.0)
        if not np.isfinite(age_value):
            age_value = 0.5
    except (TypeError, ValueError):
        age_value = 0.5

    features = np.zeros(METADATA_FEATURE_DIM, dtype=np.float32)
    features[0] = age_value

    sex_key = str(sex).strip().lower() if pd.notna(sex) else "unknown"
    sex_index = SEX_ENCODING.get(sex_key, SEX_ENCODING["unknown"])
    features[1 + sex_index] = 1.0

    location_key = (
        str(localization).strip().lower()
        if pd.notna(localization) else "unknown"
    )
    location_index = LOCALIZATION_ENCODING.get(
        location_key, LOCALIZATION_ENCODING["unknown"]
    )
    location_offset = 1 + len(SEX_ENCODING)
    features[location_offset + location_index] = 1.0
    return features


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Load HAM10000 metadata without dropping images sharing a lesion_id."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")
    frame = pd.read_csv(path)
    required = {"image_id", "lesion_id", "dx", "age", "sex", "localization"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Metadata CSV is missing required columns: {sorted(missing)}")
    if frame["image_id"].duplicated().any():
        duplicates = frame.loc[frame["image_id"].duplicated(), "image_id"].tolist()
        raise ValueError(f"Duplicate image_id values found: {duplicates[:5]}")
    unknown_labels = set(frame["dx"].dropna()) - set(HAM10000_CLASSES)
    if unknown_labels:
        raise ValueError(f"Unknown HAM10000 diagnosis labels: {sorted(unknown_labels)}")
    return frame


def split_by_lesion(
    frame: pd.DataFrame,
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42,
    group_column: str = "lesion_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows by lesion group; fractions are proportions of the full dataset.

    GroupShuffleSplit prioritises lesion isolation rather than exact class
    stratification. Inspect class support in each resulting partition.
    """
    if not 0 < val_split < 1 or not 0 < test_split < 1:
        raise ValueError("val_split and test_split must both be between 0 and 1")
    if val_split + test_split >= 1:
        raise ValueError("val_split + test_split must be less than 1")
    if group_column not in frame:
        raise ValueError(f"Required grouping column {group_column!r} is missing")
    if frame[group_column].isna().any():
        raise ValueError(f"{group_column!r} contains missing values")
    if frame.empty or frame[group_column].nunique() < 3:
        raise ValueError("At least three distinct lesion groups are required")

    groups = frame[group_column].astype(str).to_numpy()
    indices = np.arange(len(frame))
    first = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=seed)
    train_val_idx, test_idx = next(first.split(indices, groups=groups))

    relative_val = val_split / (1.0 - test_split)
    second = GroupShuffleSplit(
        n_splits=1, test_size=relative_val, random_state=seed + 1
    )
    train_rel, val_rel = next(
        second.split(train_val_idx, groups=groups[train_val_idx])
    )
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]

    train = frame.iloc[train_idx].copy().reset_index(drop=True)
    val = frame.iloc[val_idx].copy().reset_index(drop=True)
    test = frame.iloc[test_idx].copy().reset_index(drop=True)

    train_groups, val_groups, test_groups = (
        set(part[group_column].astype(str)) for part in (train, val, test)
    )
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise RuntimeError("Lesion leakage detected between data partitions")
    if len(train) + len(val) + len(test) != len(frame):
        raise RuntimeError("The split did not preserve every metadata row")
    return train, val, test


class HAM10000Dataset(Dataset):
    """Load an image, its 19-dimensional metadata vector and encoded label."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dirs: Iterable[str | Path],
        transform=None,
        image_size: tuple[int, int] = IMAGE_SIZE,
    ) -> None:
        self.frame = dataframe.reset_index(drop=True).copy()
        self.image_dirs = [Path(directory) for directory in image_dirs]
        self.transform = transform
        self.image_size = image_size

        required = {"image_id", "dx", "age", "sex", "localization"}
        missing = required.difference(self.frame.columns)
        if missing:
            raise ValueError(f"Dataset frame is missing columns: {sorted(missing)}")
        if not self.image_dirs:
            raise ValueError("At least one image directory must be provided")

    def __len__(self) -> int:
        return len(self.frame)

    def _resolve_image(self, image_id: str) -> Path:
        for directory in self.image_dirs:
            for suffix in (".jpg", ".jpeg", ".png"):
                candidate = directory / f"{image_id}{suffix}"
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(f"Image not found for image_id={image_id!r}")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        image_id = str(row["image_id"])
        with Image.open(self._resolve_image(image_id)) as source:
            image = source.convert("RGB").resize(
                (self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR
            )
            image_array = np.asarray(image)

        if self.transform is not None:
            transformed = self.transform(image=image_array)
            image_tensor = (
                transformed["image"] if isinstance(transformed, dict) else transformed
            )
        else:
            image_tensor = (
                torch.from_numpy(image_array.copy()).permute(2, 0, 1).float() / 255.0
            )
            mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
            image_tensor = (image_tensor - mean) / std

        label_name = str(row["dx"])
        if label_name not in HAM10000_CLASSES:
            raise ValueError(f"Unknown HAM10000 label {label_name!r}")
        metadata_tensor = torch.from_numpy(
            encode_metadata(row["age"], row["sex"], row["localization"])
        )
        return {
            "image": image_tensor,
            "metadata": metadata_tensor,
            "label": torch.tensor(HAM10000_CLASSES[label_name], dtype=torch.long),
            "image_id": image_id,
        }
