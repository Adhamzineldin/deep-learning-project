"""The fine-tuning loop.

``fit`` receives the model and the DataLoaders instead of creating them, so
the same loop can be tested on a tiny model and reused by the seed runner.

After every epoch it scores the validation set and keeps the weights with the
best validation F1 (the paper: "save the best model on the validation set").
The test set is never touched here.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from bert_fine_tune.checkpoints import save_weights
from bert_fine_tune.optimization import build_optimizer, build_scheduler
from bert_fine_tune.utils import write_json

CHECKPOINT_NAME = "best_model.pt"


@dataclass
class EpochScores:
    loss: float
    accuracy: float
    f1: float


@dataclass
class TrainingResult:
    best_epoch: int = 0
    best_val_f1: float = -1.0
    history: list = field(default_factory=list)
    training_seconds: float = 0.0
    checkpoint_path: Path | None = None


def move_to_device(batch: dict, device) -> dict:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def split_inputs(batch: dict):
    """Separate the model inputs from the labels."""
    inputs = {name: tensor for name, tensor in batch.items() if name != "labels"}
    return inputs, batch["labels"]


def summarize(total_loss: float, labels: list, predictions: list) -> EpochScores:
    return EpochScores(
        loss=total_loss / len(labels),
        accuracy=accuracy_score(labels, predictions),
        f1=f1_score(labels, predictions, zero_division=0),
    )


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device, max_grad_norm) -> EpochScores:
    model.train()  # dropout on
    total_loss, all_labels, all_predictions = 0.0, [], []

    for batch in loader:
        inputs, labels = split_inputs(move_to_device(batch, device))

        optimizer.zero_grad()
        logits = model(**inputs)
        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()  # the learning rate changes after every batch

        total_loss += loss.item() * len(labels)
        all_labels += labels.tolist()
        all_predictions += logits.argmax(dim=1).tolist()

    return summarize(total_loss, all_labels, all_predictions)


@torch.no_grad()
def predict(model, loader, device):
    """Return (true labels, predicted labels, total loss) for a whole split."""
    model.eval()  # dropout off
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, all_labels, all_predictions = 0.0, [], []

    for batch in loader:
        inputs, labels = split_inputs(move_to_device(batch, device))
        logits = model(**inputs)
        total_loss += loss_fn(logits, labels).item()
        all_labels += labels.tolist()
        all_predictions += logits.argmax(dim=1).tolist()

    return all_labels, all_predictions, total_loss


@torch.no_grad()
def predict_probabilities(model, loader, device):
    """Return (true labels, class probabilities of shape (n, 2)) for a whole split."""
    model.eval()
    all_labels, all_probabilities = [], []
    for batch in loader:
        inputs, labels = split_inputs(move_to_device(batch, device))
        all_probabilities.append(torch.softmax(model(**inputs), dim=1).cpu())
        all_labels += labels.tolist()
    return np.array(all_labels), torch.cat(all_probabilities).numpy()


def evaluate(model, loader, device) -> EpochScores:
    labels, predictions, total_loss = predict(model, loader, device)
    return summarize(total_loss, labels, predictions)


def history_row(epoch: int, train: EpochScores, val: EpochScores, seconds: float) -> dict:
    return {
        "epoch": epoch,
        "train_loss": train.loss, "train_accuracy": train.accuracy, "train_f1": train.f1,
        "val_loss": val.loss, "val_accuracy": val.accuracy, "val_f1": val.f1,
        "epoch_seconds": seconds,
    }


def log_epoch(row: dict, epochs: int) -> None:
    print(
        f"Epoch {row['epoch']}/{epochs} | "
        f"train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f} | "
        f"val loss {row['val_loss']:.4f} acc {row['val_accuracy']:.4f} f1 {row['val_f1']:.4f} | "
        f"{row['epoch_seconds']:.0f}s",
        flush=True,
    )


def save_progress(result: TrainingResult, config, output_dir: Path) -> None:
    """Write the history and summary after every epoch, so a crash loses little."""
    pd.DataFrame(result.history).to_csv(output_dir / "training_history.csv", index=False)
    write_json({
        "best_epoch": result.best_epoch,
        "best_validation_f1": result.best_val_f1,
        "training_seconds": result.training_seconds,
        "checkpoint": CHECKPOINT_NAME,
        "config": config.to_dict(),
    }, output_dir / "training_summary.json")


def fit(model, loaders: dict, config, device, output_dir: Path) -> TrainingResult:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, steps_per_epoch=len(loaders["train"]))
    result = TrainingResult(checkpoint_path=output_dir / CHECKPOINT_NAME)
    started = time.time()

    for epoch in range(1, config.epochs + 1):
        epoch_started = time.time()
        train_scores = train_one_epoch(
            model, loaders["train"], optimizer, scheduler, loss_fn, device, config.max_grad_norm
        )
        val_scores = evaluate(model, loaders["validation"], device)

        row = history_row(epoch, train_scores, val_scores, time.time() - epoch_started)
        result.history.append(row)
        log_epoch(row, config.epochs)

        if val_scores.f1 > result.best_val_f1:
            result.best_val_f1, result.best_epoch = val_scores.f1, epoch
            save_weights(model, result.checkpoint_path)
            print(f"  new best validation F1 -> saved {CHECKPOINT_NAME}")

        result.training_seconds = time.time() - started
        save_progress(result, config, output_dir)

    return result
