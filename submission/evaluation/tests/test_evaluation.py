import pandas as pd
import pytest

from submission.evaluation.metrics import classification_metrics
from submission.evaluation.compare import validate_test_sets


def test_classification_metrics_calculates_accuracy():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    metrics = classification_metrics(y_true, y_pred)

    assert metrics["samples"] == 4
    assert metrics["accuracy"] == 0.75
    assert metrics["error_rate"] == 0.25


def test_classification_metrics_calculates_confusion_matrix():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 0]

    metrics = classification_metrics(y_true, y_pred)

    assert metrics["confusion_matrix"] == [
        [1, 1],
        [1, 1],
    ]


def test_classification_metrics_rejects_different_lengths():
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [0])


def test_classification_metrics_rejects_empty_input():
    with pytest.raises(ValueError):
        classification_metrics([], [])


def test_validate_test_sets_accepts_identical_samples():
    mlp_df = pd.DataFrame({
        "row_index": [0, 1, 2],
        "y_true": [0, 1, 0],
        "y_pred": [0, 1, 1],
    })

    bert_df = pd.DataFrame({
        "row_index": [0, 1, 2],
        "y_true": [0, 1, 0],
        "y_pred": [0, 0, 0],
    })

    validate_test_sets(mlp_df, bert_df)


def test_validate_test_sets_rejects_different_samples():
    mlp_df = pd.DataFrame({
        "row_index": [0, 1, 2],
        "y_true": [0, 1, 0],
        "y_pred": [0, 1, 1],
    })

    bert_df = pd.DataFrame({
        "row_index": [0, 2, 3],
        "y_true": [0, 0, 1],
        "y_pred": [0, 0, 1],
    })

    with pytest.raises(ValueError):
        validate_test_sets(mlp_df, bert_df)