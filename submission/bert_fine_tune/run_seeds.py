"""Bonus experiment: the paper's model vs. our modified models, 3 seeds each.

Guidelines, section 9: compare the modified model with our implementation of
the original on the same split, run each 3 times with different seeds, report
the average, choose the change on the validation set and use the test set
only once. So the experiment has two phases:

1. Validation phase - train every variant with every seed and score the
   VALIDATION set only.
2. Test phase - pick the candidate with the highest mean validation macro F1
   (a rule fixed before any run), then score the TEST set once for the
   original and the chosen candidate. The other candidates are never tested.

Variants (each one is the paper's config with one setting changed):
    original      [CLS] pooling (the paper)
    mean_pooling  average of the last layer over the real tokens
    max_pooling   largest value of each feature over the real tokens

From the ``submission`` folder, on a GPU:

    python -m bert_fine_tune.run_seeds
    python -m bert_fine_tune.run_seeds --work-dir C:/bert_runs   # where checkpoints go

Writes to ``results/bonus/``:
    runs.csv      one row per (variant, seed): validation scores, and test
                  scores for the two tested variants
    summary.csv   mean and standard deviation per variant
"""

import argparse
import shutil
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from bert_fine_tune.config import BertConfig
from bert_fine_tune.evaluate import evaluate_checkpoint
from bert_fine_tune.train import run_training
from project_paths import BONUS_RESULTS_DIR

ORIGINAL = "original"
VARIANTS = {
    ORIGINAL: {},
    "mean_pooling": {"pooling": "mean"},
    "max_pooling": {"pooling": "max"},
}
DEFAULT_SEEDS = (1, 2, 3)
SELECTION_METRIC = "val_macro_f1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/seed_runs"),
                        help="checkpoints are kept here until the test phase, then deleted")
    parser.add_argument("--results-dir", type=Path, default=BONUS_RESULTS_DIR)
    return parser.parse_args(argv)


def variant_config(variant: str, seed: int) -> BertConfig:
    return replace(BertConfig(), seed=seed, **VARIANTS[variant])


def validation_phase(seeds, work_dir: Path) -> list[dict]:
    """Train every variant with every seed; score the validation set only."""
    runs = []
    for variant in VARIANTS:
        for seed in seeds:
            print(f"\n===== {variant}, seed {seed} =====")
            config = variant_config(variant, seed)
            training = run_training(config, work_dir / f"{variant}_seed{seed}")
            validation, _, _ = evaluate_checkpoint(config, training.checkpoint_path, split="validation")
            runs.append({
                "variant": variant, "seed": seed, "best_epoch": training.best_epoch,
                "val_accuracy": validation["accuracy"], "val_macro_f1": validation["macro_f1"],
                "checkpoint": str(training.checkpoint_path),
            })
    return runs


def choose_candidate(runs: pd.DataFrame) -> str:
    """The modified variant with the highest mean validation score."""
    candidates = runs[runs["variant"] != ORIGINAL]
    return candidates.groupby("variant")[SELECTION_METRIC].mean().idxmax()


def test_phase(runs: pd.DataFrame, tested_variants: list) -> pd.DataFrame:
    """Score the test set once per run, only for the tested variants."""
    runs = runs.copy()
    for index, run in runs[runs["variant"].isin(tested_variants)].iterrows():
        config = variant_config(run["variant"], run["seed"])
        test, _, _ = evaluate_checkpoint(config, Path(run["checkpoint"]), split="test")
        runs.loc[index, ["test_accuracy", "test_error_rate", "test_macro_f1"]] = (
            test["accuracy"], test["error_rate"], test["macro_f1"])
    return runs


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    scores = runs.drop(columns=["seed", "best_epoch", "checkpoint"], errors="ignore")
    return scores.groupby("variant").agg(["mean", "std"])


def main(argv=None) -> None:
    args = parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    runs = pd.DataFrame(validation_phase(args.seeds, args.work_dir))
    chosen = choose_candidate(runs)
    print(f"\nChosen on validation ({SELECTION_METRIC}): {chosen}")

    runs = test_phase(runs, [ORIGINAL, chosen])
    shutil.rmtree(args.work_dir)  # nine checkpoints of ~418 MB each

    runs.drop(columns=["checkpoint"]).to_csv(args.results_dir / "runs.csv", index=False)
    summary = summarize_runs(runs)
    summary.to_csv(args.results_dir / "summary.csv")
    print("\nMean and standard deviation over seeds:")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
