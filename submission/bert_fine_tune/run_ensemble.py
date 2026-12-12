"""Bonus round 2: an ensemble of three BERTs (protocol: results/bonus/round2_protocol.md).

1. Train nine BERTs with the paper's settings (seeds listed in ENSEMBLES), keeping each one's
   best-validation epoch. Every finished member is saved, so a restart skips it.
2. Validation gate: score each 3-model ensemble on VALIDATION only. The test set is used only
   if the ensembles' mean validation macro F1 beats round 1's original model.
3. If the gate passes, score each ensemble (and, for comparison, its three members) on TEST once.

From the ``submission`` folder, on a GPU (~1.5 h on an RTX 4070 Laptop):

    python -m bert_fine_tune.run_ensemble --work-dir C:/bert_ensemble

Writes results/bonus/round2_runs.csv and round2_summary.csv.
"""

import argparse
import shutil
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from bert_fine_tune.checkpoints import load_weights
from bert_fine_tune.config import BertConfig
from bert_fine_tune.data import load_dataloaders
from bert_fine_tune.ensemble import ensemble_predictions
from bert_fine_tune.model import build_model
from bert_fine_tune.reproducibility import pick_device
from bert_fine_tune.train import run_training
from bert_fine_tune.training import predict_probabilities
from evaluation.metrics import classification_metrics
from project_paths import BONUS_RESULTS_DIR

# Fixed in round2_protocol.md before any run.
ENSEMBLES = {"A": (11, 12, 13), "B": (21, 22, 23), "C": (31, 32, 33)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/ensemble_runs"),
                        help="member checkpoints and probabilities (kept until the end)")
    parser.add_argument("--results-dir", type=Path, default=BONUS_RESULTS_DIR)
    return parser.parse_args(argv)


# ------------------------------------------------------------- one member

def member_dir(work_dir: Path, seed: int) -> Path:
    return work_dir / f"seed{seed}"


def train_member(seed: int, work_dir: Path) -> Path:
    """Train one member unless a previous session already did."""
    checkpoint = member_dir(work_dir, seed) / "best_model.pt"
    if not checkpoint.exists():
        print(f"\n===== member seed {seed} =====")
        run_training(replace(BertConfig(), seed=seed), member_dir(work_dir, seed))
    return checkpoint


def member_probabilities(seed: int, work_dir: Path, split: str):
    """(labels, probabilities) of one member on one split, cached as .npy files."""
    folder = member_dir(work_dir, seed)
    labels_path, probs_path = folder / f"{split}_labels.npy", folder / f"{split}_probs.npy"
    if not probs_path.exists():
        config = replace(BertConfig(), seed=seed)
        device = pick_device()
        model = build_model(config)
        load_weights(model, folder / "best_model.pt", device)
        labels, probabilities = predict_probabilities(model, load_dataloaders(config)[split], device)
        np.save(labels_path, labels)
        np.save(probs_path, probabilities)
    return np.load(labels_path), np.load(probs_path)


# ------------------------------------------------------------ one ensemble

def score_ensemble(seeds, work_dir: Path, split: str) -> dict:
    """Scores of the ensemble and the mean scores of its members on one split."""
    results = [member_probabilities(seed, work_dir, split) for seed in seeds]
    labels = results[0][0]
    if not all(np.array_equal(labels, other) for other, _ in results):
        raise RuntimeError("members disagree on the labels: rows are not aligned")

    probabilities = [probs for _, probs in results]
    ensemble = classification_metrics(labels, ensemble_predictions(probabilities))
    members = [classification_metrics(labels, probs.argmax(axis=1)) for probs in probabilities]
    return {
        f"{split}_accuracy": ensemble["accuracy"],
        f"{split}_macro_f1": ensemble["macro_f1"],
        f"{split}_members_accuracy": float(np.mean([m["accuracy"] for m in members])),
        f"{split}_members_macro_f1": float(np.mean([m["macro_f1"] for m in members])),
    }


# ------------------------------------------------------------------ phases

def original_validation_f1(results_dir: Path) -> float:
    """Round 1's original model: mean validation macro F1 over seeds 1-3 (the comparator)."""
    summary = pd.read_csv(results_dir / "summary.csv", header=[0, 1], index_col=0)
    return float(summary.loc["original", ("val_macro_f1", "mean")])


def validation_phase(work_dir: Path) -> pd.DataFrame:
    rows = []
    for name, seeds in ENSEMBLES.items():
        for seed in seeds:
            train_member(seed, work_dir)
        rows.append({"ensemble": name, "seeds": " ".join(map(str, seeds)),
                     **score_ensemble(seeds, work_dir, "validation")})
    return pd.DataFrame(rows)


def test_phase(runs: pd.DataFrame, work_dir: Path) -> pd.DataFrame:
    test_rows = [score_ensemble(ENSEMBLES[name], work_dir, "test") for name in runs["ensemble"]]
    return pd.concat([runs, pd.DataFrame(test_rows)], axis=1)


def summarize(runs: pd.DataFrame, gate_passed: bool, comparator: float) -> pd.DataFrame:
    scores = runs.drop(columns=["ensemble", "seeds"])
    summary = scores.agg(["mean", "std"]).T
    summary.loc["gate_threshold_val_macro_f1"] = [comparator, np.nan]
    summary.loc["gate_passed"] = [float(gate_passed), np.nan]
    return summary


def main(argv=None) -> None:
    args = parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    comparator = original_validation_f1(args.results_dir)

    runs = validation_phase(args.work_dir)
    gate_passed = runs["validation_macro_f1"].mean() > comparator
    print(f"\nEnsemble validation macro F1 {runs['validation_macro_f1'].mean():.4f} "
          f"vs. original {comparator:.4f} -> gate {'passed' if gate_passed else 'failed'}")

    if gate_passed:
        runs = test_phase(runs, args.work_dir)
    runs.to_csv(args.results_dir / "round2_runs.csv", index=False)
    summary = summarize(runs, gate_passed, comparator)
    summary.to_csv(args.results_dir / "round2_summary.csv")
    print(summary.round(4).to_string())
    shutil.rmtree(args.work_dir)  # nine checkpoints of ~418 MB each


if __name__ == "__main__":
    main()
