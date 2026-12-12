"""Test metrics required by the project guidelines (section 7).

Both models are scored by these functions, so their numbers are directly
comparable:

* accuracy and error rate (the paper reports test error rate),
* per-class precision, recall and F1,
* macro-averaged F1,
* the confusion matrix.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CLASS_NAMES = ("negative", "positive")
LABELS = (0, 1)


def classification_metrics(y_true, y_pred) -> dict:
    """Return every required metric as a JSON-friendly dictionary."""
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=list(LABELS), target_names=list(CLASS_NAMES),
        output_dict=True, zero_division=0,
    )
    per_class = {
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1": report[name]["f1-score"],
            "support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    }
    return {
        "samples": len(y_true),
        "accuracy": accuracy,
        "error_rate": 1.0 - accuracy,
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": per_class,
        # Rows are the true class, columns the predicted class.
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist(),
    }


def save_predictions(y_true, y_pred, path: Path) -> None:
    """Save one row per test review: its position, true label and prediction."""
    pd.DataFrame({
        "row_index": np.arange(len(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
    }).to_csv(path, index=False)


def load_predictions(path: Path):
    """Read a file written by ``save_predictions``."""
    frame = pd.read_csv(path)
    return frame["y_true"].to_numpy(), frame["y_pred"].to_numpy()


def save_metrics(metrics: dict, output_dir: Path) -> None:
    """Write ``test_metrics.json`` and a readable ``confusion_matrix.csv``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(metrics, output_dir / "test_metrics.json")

    matrix = pd.DataFrame(
        metrics["confusion_matrix"],
        index=[f"actual_{name}" for name in CLASS_NAMES],
        columns=[f"predicted_{name}" for name in CLASS_NAMES],
    )
    matrix.to_csv(output_dir / "confusion_matrix.csv")


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def format_metrics(metrics: dict, title: str) -> str:
    """Return the metrics as a short text block for the terminal."""
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    lines = [
        f"===== {title} =====",
        f"Accuracy   : {metrics['accuracy']:.4f}",
        f"Error rate : {metrics['error_rate']:.4f}",
        f"Macro F1   : {metrics['macro_f1']:.4f}",
        "",
        f"{'class':<10}{'precision':>10}{'recall':>10}{'f1':>10}",
    ]
    for name, scores in metrics["per_class"].items():
        lines.append(
            f"{name:<10}{scores['precision']:>10.4f}"
            f"{scores['recall']:>10.4f}{scores['f1']:>10.4f}"
        )
    lines += [
        "",
        "Confusion matrix (rows = actual, columns = predicted)",
        f"{'':<10}{'negative':>10}{'positive':>10}",
        f"{'negative':<10}{tn:>10}{fp:>10}",
        f"{'positive':<10}{fn:>10}{tp:>10}",
    ]
    return "\n".join(lines)
