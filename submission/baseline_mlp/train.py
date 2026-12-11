"""Train and test the TF-IDF + MLP baseline (runs on CPU in under 30 seconds).

From the ``submission`` folder:

    python -m baseline_mlp.train
    python -m baseline_mlp.train --epochs 20 --out results/baseline_mlp
"""

import argparse
from pathlib import Path

import torch

from preprocessing.tfidf_pipeline import build_tfidf_features
from project_paths import BASELINE_RESULTS_DIR

from .model import build_mlp
from .reporting import CHECKPOINT_NAME, print_summary, save_artifacts
from .training import evaluate, initialize_runtime, train


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--out", type=Path, default=BASELINE_RESULTS_DIR)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = initialize_runtime()

    features = build_tfidf_features()
    X, y = features["X"], features["y"]
    model = build_mlp(X["train"].shape[1])
    loss_fn = torch.nn.CrossEntropyLoss()
    checkpoint = args.out / CHECKPOINT_NAME

    training = train(model, X, y, loss_fn, args.epochs, checkpoint, rng)
    test = evaluate(model, X["test"], y["test"], loss_fn, checkpoint)
    metrics = save_artifacts(args.out, features, training, test, args.epochs)
    print_summary(training, test, metrics, args.out)


if __name__ == "__main__":
    main()
