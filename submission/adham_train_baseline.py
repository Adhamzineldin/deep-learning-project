"""Train and evaluate the Member 4 baseline from the shared dataset splits."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report

from adham_mlp import DROPOUT_RATE, HIDDEN_SIZE, build_mlp
from preprocessing.tfidf_pipeline import build_tfidf_features

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts" / "adham_baseline"


def run_epoch(model, features, labels, loss_fn, row_order, optimizer=None):
    """Process one split and return the mean loss, accuracy, and predictions."""
    training = optimizer is not None
    # Dropout is active while learning. Validation and test use every unit.
    model.train(training)
    total_loss = 0.0
    predictions = np.empty(len(labels), dtype=np.int64)

    with torch.set_grad_enabled(training):
        for start in range(0, len(row_order), BATCH_SIZE):
            rows = row_order[start : start + BATCH_SIZE]
            # Store the mostly empty TF-IDF matrix sparsely and densify one
            # batch at a time. Each target is a class index for cross-entropy.
            inputs = torch.from_numpy(features[rows].toarray())
            targets = torch.as_tensor(labels[rows], dtype=torch.long)
            logits = model(inputs)
            loss = loss_fn(logits, targets)

            if training:
                # Backpropagation measures how each weight affected the loss.
                # Adam uses those gradients to update the model's weights.
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Weight by batch size so the last, smaller batch counts fairly.
            total_loss += loss.item() * len(rows)
            predictions[rows] = logits.detach().argmax(dim=1).numpy()

    accuracy = float(np.mean(predictions == labels))
    return total_loss / len(labels), accuracy, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    args.out.mkdir(parents=True, exist_ok=True)

    # Separate seeds control PyTorch's initialization/dropout and batch order.
    torch.manual_seed(SEED)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rng = np.random.default_rng(SEED)

    # Reuse Member 3's vocabulary and IDF fitting rules on the shared splits.
    # The vectorizer learns from training reviews only.
    features = build_tfidf_features()
    X, y = features["X"], features["y"]
    input_size = X["train"].shape[1]
    model = build_mlp(input_size)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    checkpoint = args.out / "adham_mlp.pt"
    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    val_order = np.arange(len(y["validation"]))

    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_order = rng.permutation(len(y["train"]))
        train_loss, train_accuracy, _ = run_epoch(
            model, X["train"], y["train"], loss_fn, train_order, optimizer
        )
        val_loss, val_accuracy, _ = run_epoch(
            model, X["validation"], y["validation"], loss_fn, val_order
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, accuracy {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f}, accuracy {val_accuracy:.2%}",
            flush=True,
        )

        # Validation loss measures how well the scores generalize to unseen
        # reviews. Checkpoint selection uses only these validation results.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)

    training_seconds = perf_counter() - started
    if not best_epoch:
        raise RuntimeError("Training produced no checkpoint with finite validation loss.")

    # Evaluate the selected checkpoint once, in the shared CSV's row order.
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    test_order = np.arange(len(y["test"]))
    test_loss, test_accuracy, test_predictions = run_epoch(
        model, X["test"], y["test"], loss_fn, test_order
    )
    report = classification_report(
        y["test"], test_predictions, labels=[0, 1],
        target_names=["negative", "positive"], output_dict=True, zero_division=0,
    )

    pd.DataFrame(history).to_csv(args.out / "adham_training_log.csv", index=False)
    pd.DataFrame({
        "row_index": test_order,
        "y_true": y["test"],
        "y_pred": test_predictions,
    }).to_csv(args.out / "adham_test_predictions.csv", index=False)
    joblib.dump(features["vectorizer"], args.out / "adham_tfidf.joblib")

    vectorizer = features["vectorizer"]
    metrics = {
        "config": {
            "seed": SEED,
            "epochs": args.epochs,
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
        },
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": history[best_epoch - 1]["val_accuracy"],
        "training_seconds": training_seconds,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_report": report,
    }
    with (args.out / "adham_results.json").open("w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2, allow_nan=False)
        output.write("\n")

    print(f"Best epoch: {best_epoch} | training and validation: {training_seconds:.1f}s")
    print(f"Test loss: {test_loss:.4f} | test accuracy: {test_accuracy:.2%}")
    print(f"Saved baseline artifacts to {args.out.resolve()}")


if __name__ == "__main__":
    main()
