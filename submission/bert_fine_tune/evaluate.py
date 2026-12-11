"""Score the fine-tuned BERT checkpoint on the test split (used once, at the end).

From the ``submission`` folder:

    python -m bert_fine_tune.evaluate
    python -m bert_fine_tune.evaluate --checkpoint outputs/run1/best_model.pt

Needs ``bert_fine_tune/best_model.pt`` (download it from the team's Google
Drive; see README). Writes to ``results/bert/``:
    test_predictions.csv, test_metrics.json, confusion_matrix.csv
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bert_fine_tune.checkpoints import load_weights, require_checkpoint
from bert_fine_tune.config import BertConfig, add_config_arguments, config_from_args
from bert_fine_tune.data import load_dataloaders
from bert_fine_tune.model import build_model
from bert_fine_tune.reproducibility import pick_device
from bert_fine_tune.training import predict
from evaluation.metrics import classification_metrics, format_metrics, save_metrics, save_predictions
from project_paths import BERT_CHECKPOINT, BERT_RESULTS_DIR


def parse_args(argv=None) -> tuple[BertConfig, Path, Path]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=BERT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=BERT_RESULTS_DIR)
    add_config_arguments(parser)  # e.g. --pooling must match the trained model
    args = parser.parse_args(argv)
    return config_from_args(args), args.checkpoint, args.output_dir


def evaluate_checkpoint(config: BertConfig, checkpoint: Path, split: str = "test") -> tuple[dict, list, list]:
    """Load the weights and score one split. Returns (metrics, labels, predictions)."""
    require_checkpoint(checkpoint)
    device = pick_device()
    model = build_model(config)
    load_weights(model, checkpoint, device)

    loader = load_dataloaders(config)[split]
    labels, predictions, _ = predict(model, loader, device)
    return classification_metrics(labels, predictions), labels, predictions


def main(argv=None) -> None:
    config, checkpoint, output_dir = parse_args(argv)
    metrics, labels, predictions = evaluate_checkpoint(config, checkpoint)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_predictions(labels, predictions, output_dir / "test_predictions.csv")
    save_metrics(metrics, output_dir)

    print(format_metrics(metrics, "BERT - test set"))
    print(f"\nSaved results to {output_dir}")


if __name__ == "__main__":
    main()
