"""Evaluation helpers; report class-wise results, not accuracy alone."""
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def classification_metrics(y_true, y_pred, class_names=None) -> dict:
    """Calculate classification metrics with a stable class order.

    When class_names is supplied, labels are assumed to be encoded as
    0..len(class_names)-1. Explicit labels keep the confusion matrix and
    class-wise report stable when a class is absent from an evaluation split.
    """
    labels = list(range(len(class_names))) if class_names is not None else None

    if class_names is not None and len(class_names) == 0:
        raise ValueError("class_names must contain at least one class name")

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": report,
    }
