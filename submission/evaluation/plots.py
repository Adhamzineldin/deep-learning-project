
"""Create evaluation plots for MLP and BERT."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CLASS_LABELS = ["Negative", "Positive"]


def plot_confusion_matrix(metrics, model_name, output_dir):
    """Plot and save the model confusion matrix."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    matrix = metrics["confusion_matrix"]

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_title(f"{model_name} - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_LABELS)
    ax.set_yticklabels(CLASS_LABELS)

    threshold = max(max(row) for row in matrix) / 2

    for row in range(2):
        for col in range(2):
            value = matrix[row][col]

            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=12
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    file_path = output_dir / f"{model_name.lower()}_confusion_matrix.png"
    fig.savefig(file_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return file_path


def plot_training_curves(history_path, model_name, output_dir):
    """
    Plot training and validation loss and accuracy.

    Expected columns:
        epoch, train_loss, train_accuracy,
        val_loss, val_accuracy
    """

    history_path = Path(history_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not history_path.exists():
        raise FileNotFoundError(
            f"Training history not found: {history_path}"
        )

    history = pd.read_csv(history_path)

    required_columns = {
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy"
    }

    missing = required_columns - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {history_path.name}: {sorted(missing)}"
        )

    if history.empty:
        raise ValueError(f"Training history is empty: {history_path}")

    epochs = history["epoch"]

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )

    ax.plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    ax.set_title(f"{model_name} - Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    loss_path = output_dir / f"{model_name.lower()}_loss_curve.png"
    fig.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    ax.plot(
        epochs,
        history["val_accuracy"],
        marker="o",
        label="Validation Accuracy"
    )

    ax.set_title(f"{model_name} - Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    accuracy_path = output_dir / f"{model_name.lower()}_accuracy_curve.png"
    fig.savefig(accuracy_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return loss_path, accuracy_path
