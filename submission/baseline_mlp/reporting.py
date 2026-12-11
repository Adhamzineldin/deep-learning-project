"""Save the baseline's results in the same format as BERT's."""

import joblib
import pandas as pd

from evaluation.metrics import (
    classification_metrics,
    format_metrics,
    save_metrics,
    save_predictions,
    write_json,
)

from .model import DROPOUT_RATE, HIDDEN_SIZE
from .training import BATCH_SIZE, LEARNING_RATE, SEED

CHECKPOINT_NAME = "mlp.pt"
VECTORIZER_NAME = "tfidf_vectorizer.joblib"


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


def build_training_summary(features, training, test, epochs):
    config = build_model_config(features["X"]["train"].shape[1], features["vectorizer"], epochs)
    return {
        "config": config,
        "best_epoch": training.best_epoch,
        "best_val_loss": training.best_val_loss,
        "best_val_accuracy": training.history[training.best_epoch - 1]["val_accuracy"],
        "training_seconds": training.training_seconds,
        "test_loss": test.loss,
    }


def save_artifacts(output_dir, features, training, test, epochs) -> dict:
    """Write every result file and return the test metrics."""
    y_test = features["y"]["test"]
    metrics = classification_metrics(y_test, test.predictions)

    pd.DataFrame(training.history).to_csv(output_dir / "training_history.csv", index=False)
    save_predictions(y_test, test.predictions, output_dir / "test_predictions.csv")
    save_metrics(metrics, output_dir)
    write_json(build_training_summary(features, training, test, epochs),
               output_dir / "training_summary.json")
    joblib.dump(features["vectorizer"], output_dir / VECTORIZER_NAME)
    return metrics


def print_summary(training, test, metrics, output_dir):
    print(f"Best epoch: {training.best_epoch} | training and validation: {training.training_seconds:.1f}s")
    print(f"Test loss: {test.loss:.4f}")
    print(format_metrics(metrics, "TF-IDF + MLP - test set"))
    print(f"Saved baseline results to {output_dir.resolve()}")
