"""Shared HAM10000 and model configuration for AuraScan research."""

from __future__ import annotations

HAM10000_CLASSES = {
    "mel": 0,
    "bkl": 1,
    "bcc": 2,
    "akiec": 3,
    "vasc": 4,
    "df": 5,
    "nv": 6,
}
CLASS_NAMES = list(HAM10000_CLASSES)
NUM_CLASSES = len(CLASS_NAMES)

LOCALIZATION_ENCODING = {
    "scalp": 0, "ear": 1, "face": 2, "back": 3, "trunk": 4,
    "chest": 5, "upper extremity": 6, "abdomen": 7,
    "lower extremity": 8, "genital": 9, "neck": 10,
    "hand": 11, "foot": 12, "acral": 13, "unknown": 14,
}
SEX_ENCODING = {"male": 0, "female": 1, "unknown": 2}

# age (1) + sex one-hot (3) + localization one-hot (15)
METADATA_FEATURE_DIM = 1 + len(SEX_ENCODING) + len(LOCALIZATION_ENCODING)
IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
