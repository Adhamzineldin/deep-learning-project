"""Regression tests for batch processing and the baseline artifact contract."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from baseline_mlp import train as train_script
from baseline_mlp.model import build_mlp
from baseline_mlp.training import initialize_runtime, run_epoch, train


def test_evaluation_preserves_row_order_and_weights_partial_batch():
    initialize_runtime()
    model = build_mlp(3)
    model.eval()
    X = csr_matrix(np.random.default_rng(42).random((65, 3), dtype=np.float32))
    y = np.arange(65) % 2
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = model(torch.from_numpy(X.toarray()))
        expected_loss = loss_fn(logits, torch.as_tensor(y)).item()
        expected_predictions = logits.argmax(dim=1).numpy()
    result = run_epoch(model, X, y, loss_fn, np.arange(65)[::-1].copy())
    assert result.loss == pytest.approx(expected_loss)
    np.testing.assert_array_equal(result.predictions, expected_predictions)
    assert result.accuracy == pytest.approx(np.mean(expected_predictions == y))
    assert not model.training


def test_training_updates_weights():
    initialize_runtime()
    model = build_mlp(2)
    before = [p.detach().clone() for p in model.parameters()]
    X = csr_matrix(np.eye(2, dtype=np.float32))
    y = np.array([0, 1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run_epoch(model, X, y, torch.nn.CrossEntropyLoss(), np.arange(2), optimizer)
    assert model.training
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_cli_saves_compatible_artifacts(tmp_path, monkeypatch):
    texts = ["bad movie", "great movie", "bad acting", "great acting"]
    vectorizer = TfidfVectorizer(dtype=np.float32).fit(texts)
    X = vectorizer.transform(texts)
    y = np.array([0, 1, 0, 1])
    splits = ("train", "validation", "test")
    features = {"vectorizer": vectorizer, "X": dict.fromkeys(splits, X),
                "y": dict.fromkeys(splits, y)}
    monkeypatch.setattr(train_script, "build_tfidf_features", lambda: features)
    train_script.main(["--epochs", "3", "--out", str(tmp_path)])
    assert {p.name for p in tmp_path.iterdir()} == {
        "mlp.pt", "training_history.csv", "test_predictions.csv", "test_metrics.json",
        "confusion_matrix.csv", "training_summary.json", "tfidf_vectorizer.joblib",
    }
    history = pd.read_csv(tmp_path / "training_history.csv")
    predictions = pd.read_csv(tmp_path / "test_predictions.csv")
    summary = json.loads((tmp_path / "training_summary.json").read_text())
    metrics = json.loads((tmp_path / "test_metrics.json").read_text())
    assert summary["best_epoch"] == int(history.loc[history.val_loss.idxmin(), "epoch"])
    np.testing.assert_array_equal(predictions.row_index, np.arange(len(y)))
    np.testing.assert_array_equal(predictions.y_true, y)
    model = build_mlp(X.shape[1])
    model.load_state_dict(torch.load(tmp_path / "mlp.pt", weights_only=True))
    model.eval()
    with torch.no_grad():
        expected = model(torch.from_numpy(X.toarray())).argmax(dim=1).numpy()
    np.testing.assert_array_equal(predictions.y_pred, expected)
    assert metrics["accuracy"] == pytest.approx(np.mean(expected == y))
    assert np.sum(metrics["confusion_matrix"]) == len(y)


def test_train_rejects_nonfinite_validation_loss(tmp_path):
    rng = initialize_runtime()
    model = build_mlp(2)
    X = {"train": csr_matrix(np.eye(2, dtype=np.float32)),
         "validation": csr_matrix(np.full((2, 2), np.nan, dtype=np.float32))}
    y = {"train": np.array([0, 1]), "validation": np.array([0, 1])}
    checkpoint = tmp_path / "model.pt"
    with pytest.raises(RuntimeError, match="no checkpoint"):
        train(model, X, y, torch.nn.CrossEntropyLoss(), 1, checkpoint, rng)
    assert not checkpoint.exists()
