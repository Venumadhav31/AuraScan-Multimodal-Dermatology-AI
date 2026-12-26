import numpy as np
import pandas as pd
import pytest

from aurascan.config import METADATA_FEATURE_DIM, NUM_CLASSES
from aurascan.data import encode_metadata, split_by_lesion


def test_metadata_encoding_has_configured_dimension_and_one_hot_fields():
    encoded = encode_metadata(45, "male", "back")
    assert encoded.shape == (METADATA_FEATURE_DIM,)
    assert METADATA_FEATURE_DIM == 19
    assert encoded.dtype == np.float32
    assert encoded[0] == pytest.approx(0.45)
    assert encoded[1:4].sum() == pytest.approx(1.0)
    assert encoded[4:].sum() == pytest.approx(1.0)


def test_missing_metadata_uses_unknown_buckets():
    encoded = encode_metadata(np.nan, None, None)
    assert encoded.shape == (19,)
    assert encoded[0] == pytest.approx(0.5)
    assert encoded[3] == 1.0
    assert encoded[-1] == 1.0


def test_lesion_split_preserves_rows_and_prevents_group_leakage():
    frame = pd.DataFrame({
        "image_id": [f"img_{i}" for i in range(60)],
        "lesion_id": [f"lesion_{i // 2}" for i in range(60)],
        "dx": ["nv", "mel"] * 30,
    })
    train, val, test = split_by_lesion(frame, val_split=0.15, test_split=0.10)

    train_groups, val_groups, test_groups = (
        set(part["lesion_id"]) for part in (train, val, test)
    )
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    assert len(train) + len(val) + len(test) == len(frame)
    assert set(pd.concat([train, val, test])["image_id"]) == set(frame["image_id"])


def test_split_rejects_invalid_fractions():
    frame = pd.DataFrame({"lesion_id": ["a", "b", "c"], "dx": ["nv"] * 3})
    with pytest.raises(ValueError):
        split_by_lesion(frame, val_split=0.5, test_split=0.5)


def test_config_has_seven_classes():
    assert NUM_CLASSES == 7
