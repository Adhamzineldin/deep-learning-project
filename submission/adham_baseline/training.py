"""Batch processing, training, checkpoint selection and evaluation."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    predictions: np.ndarray


@dataclass
class TrainingResult:
    history: list[dict]
    best_epoch: int
    best_val_loss: float
    training_seconds: float


def initialize_runtime():
    """Seed model initialization/dropout and batch shuffling separately."""
    torch.manual_seed(SEED)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return np.random.default_rng(SEED)


def iterate_batches(row_order):
    for start in range(0, len(row_order), BATCH_SIZE):
        yield row_order[start : start + BATCH_SIZE]


def prepare_batch(features, labels, rows):
    # Densify only this batch of the sparse TF-IDF matrix.
    inputs = torch.from_numpy(features[rows].toarray())
    targets = torch.as_tensor(labels[rows], dtype=torch.long)
    return inputs, targets


def process_batch(model, inputs, targets, loss_fn, optimizer=None):
    logits = model(inputs)
    loss = loss_fn(logits, targets)
    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item(), logits.detach().argmax(dim=1).numpy()


def run_epoch(model, features, labels, loss_fn, row_order, optimizer=None):
    """Process a split; retain predictions in the original row order."""
    training = optimizer is not None
    model.train(training)  # Disable dropout when validating or testing.
    total_loss = 0.0
    predictions = np.empty(len(labels), dtype=np.int64)

    with torch.set_grad_enabled(training):
        for rows in iterate_batches(row_order):
            inputs, targets = prepare_batch(features, labels, rows)
            loss, batch_predictions = process_batch(
                model, inputs, targets, loss_fn, optimizer
            )
            # Weight by batch size, including a smaller final batch.
            total_loss += loss * len(rows)
            predictions[rows] = batch_predictions

    return EpochResult(
        total_loss / len(labels),
        float(np.mean(predictions == labels)),
        predictions,
    )


def run_training_epoch(model, X, y, loss_fn, optimizer, rng):
    training = run_epoch(
        model, X["train"], y["train"], loss_fn,
        rng.permutation(len(y["train"])), optimizer,
    )
    validation = run_epoch(
        model, X["validation"], y["validation"], loss_fn,
        np.arange(len(y["validation"])),
    )
    return training, validation


def record_epoch(epoch, training, validation):
    return {
        "epoch": epoch,
        "train_loss": training.loss,
        "train_accuracy": training.accuracy,
        "val_loss": validation.loss,
        "val_accuracy": validation.accuracy,
    }


def log_epoch(epoch, epochs, training, validation):
    print(
        f"Epoch {epoch:02d}/{epochs} | "
        f"train loss {training.loss:.4f}, accuracy {training.accuracy:.2%} | "
        f"val loss {validation.loss:.4f}, accuracy {validation.accuracy:.2%}",
        flush=True,
    )


def train(model, X, y, loss_fn, epochs, checkpoint, rng):
    """Train and save the checkpoint with the lowest finite validation loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    started = perf_counter()

    for epoch in range(1, epochs + 1):
        training, validation = run_training_epoch(model, X, y, loss_fn, optimizer, rng)
        history.append(record_epoch(epoch, training, validation))
        log_epoch(epoch, epochs, training, validation)
        if np.isfinite(validation.loss) and validation.loss < best_val_loss:
            best_val_loss = validation.loss
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)

    training_seconds = perf_counter() - started
    if not best_epoch:
        raise RuntimeError("Training produced no checkpoint with finite validation loss.")

    return TrainingResult(history, best_epoch, best_val_loss, training_seconds)


def evaluate(model, features, labels, loss_fn, checkpoint):
    """Evaluate the selected checkpoint without updating weights."""
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return run_epoch(model, features, labels, loss_fn, np.arange(len(labels)))
