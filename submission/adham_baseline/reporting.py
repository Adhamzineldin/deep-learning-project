"""Build metrics and save the artifacts consumed by Member 6."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from .model import DROPOUT_RATE, HIDDEN_SIZE
from .training import BATCH_SIZE, LEARNING_RATE, SEED


def build_model_config(input_size, vectorizer, epochs):
    return {
        "seed": SEED,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "device": "cpu",
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "layer_sizes": [input_size, HIDDEN_SIZE, 2],
        "activation": "ReLU",
        "dropout_rate": DROPOUT_RATE,
        "tfidf": {
            "max_features": vectorizer.max_features,
            "ngram_range": vectorizer.ngram_range,
            "min_df": vectorizer.min_df,
            "sublinear_tf": vectorizer.sublinear_tf,
        },
    }


def build_metrics(features, training, test, epochs):
    config = build_model_config(
        features["X"]["train"].shape[1], features["vectorizer"], epochs
    )
    report = classification_report(
        features["y"]["test"], test.predictions, labels=[0, 1],
        target_names=["negative", "positive"], output_dict=True, zero_division=0,
    )
    return {
        "config": config,
        "best_epoch": training.best_epoch,
        "best_val_loss": training.best_val_loss,
        "best_val_accuracy": training.history[training.best_epoch - 1]["val_accuracy"],
        "training_seconds": training.training_seconds,
        "test_loss": test.loss,
        "test_accuracy": test.accuracy,
        "test_report": report,
    }


def save_predictions(output_dir, labels, predictions):
    pd.DataFrame({
        "row_index": np.arange(len(labels)),
        "y_true": labels,
        "y_pred": predictions,
    }).to_csv(output_dir / "adham_test_predictions.csv", index=False)


def save_metrics(output_dir, metrics):
    with (output_dir / "adham_results.json").open("w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2, allow_nan=False)
        output.write("\n")


def save_artifacts(output_dir, features, training, test, epochs):
    pd.DataFrame(training.history).to_csv(output_dir / "adham_training_log.csv", index=False)
    save_predictions(output_dir, features["y"]["test"], test.predictions)
    joblib.dump(features["vectorizer"], output_dir / "adham_tfidf.joblib")
    save_metrics(output_dir, build_metrics(features, training, test, epochs))


def print_summary(training, test, output_dir):
    print(f"Best epoch: {training.best_epoch} | training and validation: {training.training_seconds:.1f}s")
    print(f"Test loss: {test.loss:.4f} | test accuracy: {test.accuracy:.2%}")
    print(f"Saved baseline artifacts to {output_dir.resolve()}")
