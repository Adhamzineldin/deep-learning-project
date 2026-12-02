"""Command-line orchestration for the Member 4 baseline."""

import argparse
from pathlib import Path

import torch

from preprocessing.tfidf_pipeline import build_tfidf_features

from .model import build_mlp
from .reporting import print_summary, save_artifacts
from .training import evaluate, initialize_runtime, train

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "artifacts" / "adham_baseline"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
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
    checkpoint = args.out / "adham_mlp.pt"

    training = train(model, X, y, loss_fn, args.epochs, checkpoint, rng)
    test = evaluate(model, X["test"], y["test"], loss_fn, checkpoint)
    save_artifacts(args.out, features, training, test, args.epochs)
    print_summary(training, test, args.out)


if __name__ == "__main__":
    main()
