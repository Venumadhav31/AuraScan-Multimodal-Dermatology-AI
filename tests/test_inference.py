import numpy as np
import pytest
import torch
from PIL import Image

from aurascan.config import CLASS_NAMES, IMAGE_SIZE, METADATA_FEATURE_DIM
from aurascan.inference import (
    ONNXPredictor,
    _format_prediction,
    _probabilities_from_logits,
    preprocess_image,
    preprocess_metadata,
)


class _Input:
    def __init__(self, name):
        self.name = name


class _Output:
    def __init__(self, name):
        self.name = name


class _FakeSession:
    def __init__(self, logits):
        self.logits = np.asarray(logits, dtype=np.float32)
        self.feed = None

    def get_inputs(self):
        return [_Input("image"), _Input("metadata")]

    def get_outputs(self):
        return [_Output("output_logits")]

    def run(self, output_names, input_feed):
        self.feed = input_feed
        assert output_names == ["output_logits"]
        return [self.logits]


def test_preprocess_image_returns_normalized_single_image_tensor():
    image = Image.new("RGB", (80, 40), color=(120, 80, 30))
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1])
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_preprocess_metadata_uses_training_encoder_dimension():
    tensor = preprocess_metadata(45, "female", "back")
    assert tensor.shape == (1, METADATA_FEATURE_DIM)
    assert tensor.dtype == torch.float32


def test_softmax_is_stable_and_sums_to_one():
    probabilities = _probabilities_from_logits(
        np.array([[10000.0, 9999.0, 9998.0, 0, 0, 0, 0]])
    )
    assert probabilities.shape == (len(CLASS_NAMES),)
    assert np.isfinite(probabilities).all()
    assert probabilities.sum() == pytest.approx(1.0)


def test_format_prediction_returns_all_configured_classes_without_diagnosis_flag():
    result = _format_prediction(np.arange(len(CLASS_NAMES), dtype=np.float32))
    assert result["predicted_class"] == CLASS_NAMES[-1]
    assert list(result["probabilities"]) == CLASS_NAMES
    assert "is_malignant" not in result
    assert "uncalibrated" in result["score_interpretation"]


def test_onnx_predictor_uses_runtime_input_names_and_cpu_arrays():
    session = _FakeSession([[0, 1, 2, 3, 4, 5, 6]])
    predictor = ONNXPredictor("unused.onnx", session=session)
    image = torch.zeros((1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1]), requires_grad=True)
    metadata = torch.zeros((1, METADATA_FEATURE_DIM), requires_grad=True)
    result = predictor.predict(image, metadata)
    assert result["predicted_class"] == CLASS_NAMES[-1]
    assert session.feed["image"].dtype == np.float32
    assert session.feed["metadata"].dtype == np.float32
    assert session.feed["image"].shape[0] == 1


def test_onnx_predictor_rejects_wrong_input_names():
    class BadSession(_FakeSession):
        def get_inputs(self):
            return [_Input("input_0"), _Input("input_1")]

    with pytest.raises(ValueError, match="inputs named"):
        ONNXPredictor("unused.onnx", session=BadSession([[0] * 7]))


def test_onnx_predictor_rejects_bad_metadata_shape():
    session = _FakeSession([[0, 1, 2, 3, 4, 5, 6]])
    predictor = ONNXPredictor("unused.onnx", session=session)
    with pytest.raises(ValueError, match="metadata_tensor"):
        predictor.predict(
            torch.zeros((1, 3, 224, 224)), torch.zeros((1, METADATA_FEATURE_DIM - 1))
        )


def test_softmax_rejects_non_finite_logits():
    with pytest.raises(ValueError, match="non-finite"):
        _probabilities_from_logits(np.array([0, 1, 2, 3, 4, 5, np.nan]))
