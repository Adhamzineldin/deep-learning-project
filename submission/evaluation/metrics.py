
"""
Evaluation metrics utilities for the Rotten Tomatoes project.

Labels:
    0 = Negative
    1 = Positive
"""

import csv
import json
from pathlib import Path


CLASS_NAMES = {
    0: "negative",
    1: "positive"
}


def _to_list(values):
    """Convert lists, NumPy arrays, or PyTorch tensors to Python lists."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()

    return list(values)


def classification_metrics(y_true, y_pred):
    """
    Calculate accuracy, precision, recall, F1-score,
    macro F1, and confusion matrix.
    """

    y_true = _to_list(y_true)
    y_pred = _to_list(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("True labels and predictions must have equal lengths.")

    if not y_true:
        raise ValueError("Cannot evaluate an empty dataset.")

    valid_labels = {0, 1}

    if not set(y_true).issubset(valid_labels):
        raise ValueError("True labels must contain only 0 and 1.")

    if not set(y_pred).issubset(valid_labels):
        raise ValueError("Predicted labels must contain only 0 and 1.")

    total = len(y_true)

    confusion = [[0, 0], [0, 0]]

    for actual, predicted in zip(y_true, y_pred):
        confusion[actual][predicted] += 1

    correct = sum(
        actual == predicted
        for actual, predicted in zip(y_true, y_pred)
    )

    accuracy = correct / total

    per_class = {}

    for label in (0, 1):
        tp = confusion[label][label]

        fp = sum(confusion[row][label] for row in (0, 1)) - tp
        fn = sum(confusion[label]) - tp

        support = sum(actual == label for actual in y_true)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[CLASS_NAMES[label]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support
        }

    macro_f1 = sum(
        per_class[name]["f1"]
        for name in CLASS_NAMES.values()
    ) / 2

    return {
        "samples": total,
        "accuracy": accuracy,
        "error_rate": 1 - accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion
    }


def format_metrics(metrics, title="Model Evaluation"):
    """Format evaluation metrics as readable text."""

    lines = [
        f"\n{'=' * 45}",
        title,
        f"{'=' * 45}",
        f"Samples: {metrics['samples']}",
        f"Accuracy: {metrics['accuracy']:.4f}",
        f"Error Rate: {metrics['error_rate']:.4f}",
        f"Macro F1: {metrics['macro_f1']:.4f}",
        "",
        "Per-class results:"
    ]

    for class_name, values in metrics["per_class"].items():
        lines.extend([
            f"\n{class_name.upper()}",
            f"  Precision: {values['precision']:.4f}",
            f"  Recall:    {values['recall']:.4f}",
            f"  F1-score:  {values['f1']:.4f}",
            f"  Support:   {values['support']}"
        ])

    lines.extend([
        "",
        "Confusion Matrix:",
        "                 Predicted",
        "               Negative Positive",
        f"Actual Negative  {metrics['confusion_matrix'][0][0]:7d} "
        f"{metrics['confusion_matrix'][0][1]:7d}",
        f"Actual Positive  {metrics['confusion_matrix'][1][0]:7d} "
        f"{metrics['confusion_matrix'][1][1]:7d}",
        "=" * 45
    ])

    return "\n".join(lines)


def write_json(data, output_path):
    """Save a Python dictionary as a JSON file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def save_metrics(metrics, output_dir):
    """
    Save metrics to test_metrics.json
    and confusion matrix to confusion_matrix.csv.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(metrics, output_dir / "test_metrics.json")

    with (output_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["actual", "negative", "positive"])

        writer.writerow([
            "negative",
            metrics["confusion_matrix"][0][0],
            metrics["confusion_matrix"][0][1]
        ])

        writer.writerow([
            "positive",
            metrics["confusion_matrix"][1][0],
            metrics["confusion_matrix"][1][1]
        ])


def save_predictions(y_true, y_pred, output_path):
    """Save actual and predicted labels to a CSV file."""

    y_true = _to_list(y_true)
    y_pred = _to_list(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("True labels and predictions must have equal lengths.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(["row_index", "y_true", "y_pred"])

        for index, (actual, predicted) in enumerate(zip(y_true, y_pred)):
            writer.writerow([index, actual, predicted])
