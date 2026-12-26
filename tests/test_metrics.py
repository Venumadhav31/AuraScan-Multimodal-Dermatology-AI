from aurascan.metrics import classification_metrics


def test_metrics_include_macro_f1_and_balanced_accuracy():
    result = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0], ["a", "b"])
    assert 0.0 <= result["macro_f1"] <= 1.0
    assert 0.0 <= result["balanced_accuracy"] <= 1.0
    assert "confusion_matrix" in result
    assert len(result["confusion_matrix"]) == 2


def test_metrics_keep_all_configured_classes_when_one_is_absent():
    result = classification_metrics(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 1, 1],
        class_names=["class_a", "class_b", "class_c"],
    )

    assert len(result["confusion_matrix"]) == 3
    assert "class_c" in result["classification_report"]
    assert result["classification_report"]["class_c"]["support"] == 0
