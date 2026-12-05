
import os
import sys
import json
from pathlib import Path

import torch

SUBMISSION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUBMISSION_DIR))

from preprocessing.bert_pipeline import build_bert_dataloaders

from bert_fine_tune.model import BERTClassifier
from bert_fine_tune.training import train_model


def main():

    output_dir = Path(
        os.environ.get("OUTPUT_DIR", "outputs")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("BERT SENTIMENT CLASSIFICATION")
    print("=" * 60)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1e9,
                2
            ),
            "GB"
        )

    else:

        print(
            "WARNING: CUDA is not available. Using CPU."
        )

    batch_size = 16
    learning_rate = 2e-5
    epochs = 4
    dropout = 0.1
    seed = 42

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("\nLoading and tokenizing dataset...")

    loaders, info = build_bert_dataloaders(
        batch_size=batch_size,
        seed=seed,
        verbose=True
    )

    print("\nDataset loading completed.")
    print("Max sequence length:", info["max_length"])

    preprocessing_info = {
        "model_name": "bert-base-uncased",
        "num_classes": 2,

        "max_length": info["max_length"],
        "length_stats": info["length_stats"],
        "truncated": info["truncated"],

        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "dropout": dropout,

        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",

        "seed": seed,
    }

    config_path = output_dir / "training_config.json"

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            preprocessing_info,
            file,
            indent=4
        )

    print(f"Training configuration saved: {config_path}")

    print("\nLoading BERT model...")

    model = BERTClassifier(
        model_name="bert-base-uncased",
        num_classes=2,
        dropout=dropout
    )

    print("Model loaded successfully.")

    print("\nStarting fine-tuning...")

    results = train_model(
        model=model,
        loaders=loaders,
        device=device,
        output_dir=output_dir,
        learning_rate=learning_rate,
        epochs=epochs
    )

    print("\nFinal training summary:")

    print(
        "Best validation F1:",
        round(results["best_val_f1"], 4)
    )

    print(
        "Best epoch:",
        results["best_epoch"]
    )

    print(
        "Training time:",
        round(
            results["training_time_sec"] / 60,
            2
        ),
        "minutes"
    )

    print("\nGenerated output files:")

    for file_path in sorted(output_dir.iterdir()):

        if file_path.is_file():

            size_mb = file_path.stat().st_size / (1024 ** 2)

            print(
                f"{file_path.name}: {size_mb:.2f} MB"
            )


if __name__ == "__main__":
    main()
