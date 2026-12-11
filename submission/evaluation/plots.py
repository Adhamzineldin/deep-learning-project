"""Training and validation curves and confusion matrices (guidelines, section 7)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window is needed
import matplotlib.pyplot as plt
import pandas as pd

# Both models write a history CSV with these columns.
CURVES = (("loss", "Loss"), ("accuracy", "Accuracy"))


def plot_training_curves(history: pd.DataFrame, title: str, output_path: Path) -> None:
    """Save one figure with loss and accuracy, train vs. validation, per epoch."""
    figure, axes = plt.subplots(1, len(CURVES), figsize=(11, 4))

    for axis, (metric, label) in zip(axes, CURVES):
        axis.plot(history["epoch"], history[f"train_{metric}"], marker="o", label="Train")
        axis.plot(history["epoch"], history[f"val_{metric}"], marker="o", label="Validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        axis.set_xticks(history["epoch"])
        axis.grid(alpha=0.3)
        axis.legend()

    figure.suptitle(title)
    save_figure(figure, output_path)


def plot_confusion_matrix(matrix, title: str, output_path: Path) -> None:
    """Save a 2 x 2 heatmap: rows are the true class, columns the prediction."""
    figure, axis = plt.subplots(figsize=(4.2, 3.6))
    axis.imshow(matrix, cmap="Blues")
    names = ("negative", "positive")
    axis.set_xticks([0, 1], labels=names)
    axis.set_yticks([0, 1], labels=names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    largest = max(max(row) for row in matrix)
    for row in range(2):
        for column in range(2):
            value = matrix[row][column]
            colour = "white" if value > largest / 2 else "black"
            axis.text(column, row, str(value), ha="center", va="center", color=colour, fontsize=13)
    axis.set_title(title)
    save_figure(figure, output_path)


def save_figure(figure, output_path: Path) -> None:
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
