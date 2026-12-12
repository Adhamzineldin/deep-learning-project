"""Checks for the shared metrics, result files and plots."""

import json

import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import (
    classification_metrics,
    format_metrics,
    load_predictions,
    save_metrics,
    save_predictions,
)
from evaluation.plots import plot_training_curves


def test_metrics_on_a_hand_checked_example():
    #            TN  TN  FP  FN  TP  TP
    y_true = [0, 0, 0, 1, 1, 1]
    y_pred = [0, 0, 1, 0, 1, 1]
    metrics = classification_metrics(y_true, y_pred)

    assert metrics["confusion_matrix"] == [[2, 1], [1, 2]]
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["error_rate"] == pytest.approx(2 / 6)
    for name in ("negative", "positive"):
        scores = metrics["per_class"][name]
        assert scores["precision"] == pytest.approx(2 / 3)
        assert scores["recall"] == pytest.approx(2 / 3)
        assert scores["support"] == 3
    assert metrics["macro_f1"] == pytest.approx(2 / 3)


def test_predictions_and_metrics_files_round_trip(tmp_path):
    y_true, y_pred = np.array([0, 1, 1]), np.array([0, 1, 0])
    save_predictions(y_true, y_pred, tmp_path / "test_predictions.csv")
    loaded_true, loaded_pred = load_predictions(tmp_path / "test_predictions.csv")
    np.testing.assert_array_equal(loaded_true, y_true)
    np.testing.assert_array_equal(loaded_pred, y_pred)

    metrics = classification_metrics(y_true, y_pred)
    save_metrics(metrics, tmp_path)
    assert json.loads((tmp_path / "test_metrics.json").read_text()) == metrics
    matrix = pd.read_csv(tmp_path / "confusion_matrix.csv", index_col=0)
    assert matrix.loc["actual_positive", "predicted_negative"] == 1
    assert "Error rate" in format_metrics(metrics, "demo")


def test_training_curves_are_drawn(tmp_path):
    history = pd.DataFrame({
        "epoch": [1, 2, 3],
        "train_loss": [0.6, 0.4, 0.2], "val_loss": [0.5, 0.45, 0.5],
        "train_accuracy": [0.7, 0.8, 0.9], "val_accuracy": [0.75, 0.78, 0.77],
    })
    output = tmp_path / "curves.png"
    plot_training_curves(history, "demo", output)
    assert output.stat().st_size > 0
