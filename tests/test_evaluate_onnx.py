"""Tests for ONNX held-out evaluation helpers."""
import pytest

from aurascan.evaluate_onnx import prediction_agreement


def test_prediction_agreement_identical_predictions():
    assert prediction_agreement([0, 1, 2], [0, 1, 2]) == 1.0


def test_prediction_agreement_partial_match():
    assert prediction_agreement([0, 1, 2, 3], [0, 2, 2, 1]) == 0.5


def test_prediction_agreement_rejects_different_lengths():
    with pytest.raises(ValueError, match="same length"):
        prediction_agreement([0, 1], [0])


def test_prediction_agreement_rejects_empty_lists():
    with pytest.raises(ValueError, match="must not be empty"):
        prediction_agreement([], [])
