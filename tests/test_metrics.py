from aurascan.metrics import classification_metrics


def test_metrics_include_macro_f1_and_balanced_accuracy():
    result = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0], ["a", "b"])
    assert 0.0 <= result["macro_f1"] <= 1.0
    assert 0.0 <= result["balanced_accuracy"] <= 1.0
    assert "confusion_matrix" in result
