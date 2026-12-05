
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from torch.optim import Adam


def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    Run one epoch.

    If optimizer is provided:
        Training mode with backpropagation.

    Otherwise:
        Evaluation mode without updating model weights.
    """

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for batch in loader:

        labels = batch["labels"].to(device)

        inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels"
        }

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):

            logits = model(**inputs)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

    average_loss = total_loss / len(loader.dataset)

    metrics = {
        "loss": average_loss,

        "accuracy": accuracy_score(
            all_labels,
            all_predictions
        ),

        "precision": precision_score(
            all_labels,
            all_predictions,
            zero_division=0
        ),

        "recall": recall_score(
            all_labels,
            all_predictions,
            zero_division=0
        ),

        "f1": f1_score(
            all_labels,
            all_predictions,
            zero_division=0
        ),
    }

    return metrics


def save_training_history(history, output_dir):
    """
    Save training history after every epoch.
    """

    history_path = output_dir / "training_history.csv"

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    print(f"Training history saved: {history_path}")


def save_best_model(model, output_dir):
    """
    Save only model weights.

    Optimizer state is intentionally excluded
    to reduce checkpoint size.
    """

    checkpoint_path = output_dir / "best_model.pt"

    temporary_path = output_dir / "best_model.tmp"

    state_dict = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }

    torch.save(state_dict, temporary_path)

    temporary_path.replace(checkpoint_path)

    print(f"Best model weights saved: {checkpoint_path}")


def save_training_summary(
    output_dir,
    best_epoch,
    best_val_f1,
    training_time_sec,
    learning_rate,
    epochs,
):
    """
    Save a summary of the completed training process.
    """

    summary = {
        "best_epoch": best_epoch,
        "best_validation_f1": best_val_f1,
        "training_time_sec": training_time_sec,
        "training_time_minutes": training_time_sec / 60,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "optimizer": "Adam",
        "checkpoint": "best_model.pt",
    }

    summary_path = output_dir / "training_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print(f"Training summary saved: {summary_path}")


def train_model(
    model,
    loaders,
    device,
    output_dir,
    learning_rate=2e-5,
    epochs=4,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_f1 = -1.0
    best_epoch = 0

    history = []

    training_start = time.time()

    print(f"Device: {device}")
    print(f"Training samples: {len(loaders['train'].dataset)}")
    print(f"Validation samples: {len(loaders['validation'].dataset)}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")
    print("Optimizer: Adam")
    print("Checkpoint: model weights only")
    print("-" * 60)

    for epoch in range(1, epochs + 1):

        epoch_start = time.time()


        train_metrics = run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )


        val_metrics = run_epoch(
            model=model,
            loader=loaders["validation"],
            criterion=criterion,
            device=device,
        )

        epoch_time = time.time() - epoch_start

        row = {
            "epoch": epoch,

            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],

            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],

            "epoch_time_sec": epoch_time,
        }

        history.append(row)

        print(f"\nEpoch {epoch}/{epochs}")

        print(
            f"Train | Loss: {train_metrics['loss']:.4f} "
            f"| Accuracy: {train_metrics['accuracy']:.4f} "
            f"| F1: {train_metrics['f1']:.4f}"
        )

        print(
            f"Val   | Loss: {val_metrics['loss']:.4f} "
            f"| Accuracy: {val_metrics['accuracy']:.4f} "
            f"| F1: {val_metrics['f1']:.4f}"
        )

        print(f"Epoch time: {epoch_time:.1f} seconds")

        if val_metrics["f1"] > best_val_f1:

            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch

            save_best_model(
                model=model,
                output_dir=output_dir
            )

            print(
                f"New best model! "
                f"Validation F1: {best_val_f1:.4f}"
            )

        save_training_history(
            history=history,
            output_dir=output_dir
        )

        save_training_summary(
            output_dir=output_dir,
            best_epoch=best_epoch,
            best_val_f1=best_val_f1,
            training_time_sec=time.time() - training_start,
            learning_rate=learning_rate,
            epochs=epochs,
        )

    total_time = time.time() - training_start

    print("\nTraining completed.")
    print(f"Best validation F1: {best_val_f1:.4f}")
    print(f"Best epoch: {best_epoch}")
    print(f"Total training time: {total_time / 60:.2f} minutes")
    print(f"Best checkpoint: {output_dir / 'best_model.pt'}")

    return {
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "training_time_sec": total_time,
        "history": history,
        "checkpoint_path": str(output_dir / "best_model.pt"),
    }
