import pandas as pd
import pytest
import torch

from aurascan.config import NUM_CLASSES
from aurascan.train import calculate_training_class_weights, select_device


def test_class_weights_are_finite_and_zero_for_absent_training_classes():
    labels = pd.Series([0, 0, 1, 1, 1, 2])
    weights = calculate_training_class_weights(labels, num_classes=NUM_CLASSES)

    assert weights.shape == (NUM_CLASSES,)
    assert torch.isfinite(weights).all()
    assert weights[3:].eq(0).all()
    assert weights[:3].gt(0).all()
    assert weights[:3].mean().item() == pytest.approx(1.0)


def test_class_weights_reject_empty_training_partition():
    with pytest.raises(ValueError, match="no labelled examples"):
        calculate_training_class_weights(pd.Series([], dtype=int))


def test_auto_device_selects_available_device():
    device = select_device("auto")
    assert device.type in {"cpu", "cuda"}
