"""Build the report's results table and training curves.

Run from the ``submission`` folder:

    python -m evaluation.compare

It reads each model's ``test_predictions.csv`` (and ``training_history.csv``
when present) from ``results/`` and writes:

    results/comparison.md            paper vs. our BERT vs. our baseline
    results/<model>/test_metrics.json, confusion_matrix.csv
    results/figures/<model>_curves.png
"""

import argparse
from pathlib import Path

import pandas as pd

from evaluation.metrics import classification_metrics, load_predictions, save_metrics
from evaluation.plots import plot_confusion_matrix, plot_training_curves
from project_paths import (
    BASELINE_RESULTS_DIR,
    BERT_RESULTS_DIR,
    BONUS_RESULTS_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
)

# Sun et al. (2019), Table 6: BERT-FiT test error rate on IMDb. The paper
# reports error rate only, so the other columns are not available.
PAPER_ROW = {
    "model": "Paper: BERT-FiT on IMDb (Sun et al., 2019, Table 6)",
    "error_rate": 0.0540,
    "accuracy": 1 - 0.0540,
}

# Our models, in the order they appear in the table.
OUR_MODELS = {
    "bert": ("Ours: BERT fine-tuned on Rotten Tomatoes", BERT_RESULTS_DIR),
    "baseline_mlp": ("Ours: TF-IDF + MLP baseline on Rotten Tomatoes", BASELINE_RESULTS_DIR),
}
SHORT_NAMES = {"bert": "BERT (test set)", "baseline_mlp": "TF-IDF + MLP (test set)"}


def score_model(key: str, title: str, results_dir: Path) -> dict | None:
    """Score a model from its saved test predictions, or None if not run yet."""
    predictions_path = results_dir / "test_predictions.csv"
    if not predictions_path.exists():
        return None
    metrics = classification_metrics(*load_predictions(predictions_path))
    save_metrics(metrics, results_dir)
    plot_confusion_matrix(metrics["confusion_matrix"], title, FIGURES_DIR / f"{key}_confusion_matrix.png")
    return metrics


def plot_history(key: str, title: str, results_dir: Path) -> Path | None:
    history_path = results_dir / "training_history.csv"
    if not history_path.exists():
        return None
    figure_path = FIGURES_DIR / f"{key}_curves.png"
    plot_training_curves(pd.read_csv(history_path), title, figure_path)
    return figure_path


def percent(value) -> str:
    return "–" if value is None else f"{100 * value:.2f}%"


def table_row(name: str, metrics: dict) -> str:
    per_class = metrics.get("per_class", {})
    cells = [
        name,
        percent(metrics.get("error_rate")),
        percent(metrics.get("accuracy")),
        percent(metrics.get("macro_f1")),
    ]
    for class_name in ("negative", "positive"):
        scores = per_class.get(class_name)
        cells.append(
            "–" if scores is None else
            f"{100 * scores['precision']:.1f} / {100 * scores['recall']:.1f} / {100 * scores['f1']:.1f}"
        )
    return "| " + " | ".join(cells) + " |"


def results_section(scored: dict) -> list[str]:
    lines = [
        "| Model | Error rate | Accuracy | Macro F1 | Negative P / R / F1 | Positive P / R / F1 |",
        "|---|---:|---:|---:|---:|---:|",
        table_row(PAPER_ROW["model"], PAPER_ROW),
    ]
    for key, (name, _) in OUR_MODELS.items():
        if scored.get(key):
            lines.append(table_row(name, scored[key]))
    return lines


def confusion_section(scored: dict) -> list[str]:
    lines = ["## Confusion matrices (rows = actual, columns = predicted)", ""]
    for key, (name, _) in OUR_MODELS.items():
        if scored.get(key):
            (tn, fp), (fn, tp) = scored[key]["confusion_matrix"]
            lines += [
                f"**{name}**", "",
                "| | Predicted negative | Predicted positive |",
                "|---|---:|---:|",
                f"| Actual negative | {tn} | {fp} |",
                f"| Actual positive | {fn} | {tp} |",
                "",
            ]
    return lines


def curves_section(figures: dict) -> list[str]:
    lines = ["## Training curves", ""]
    for key, (name, _) in OUR_MODELS.items():
        figure = figures.get(key)
        if figure:
            lines.append(f"![{name}](figures/{figure.name})")
        else:
            lines.append(f"- {name}: `training_history.csv` is missing, so no curve yet.")
    return lines


def mean_std(summary: pd.DataFrame, variant: str, column: str) -> str:
    mean, std = summary.loc[variant, (column, "mean")], summary.loc[variant, (column, "std")]
    return "not tested" if pd.isna(mean) else f"{100 * mean:.2f} ± {100 * std:.2f}"


def bonus_section() -> list[str]:
    """Mean ± standard deviation over seeds for every bonus variant, if run."""
    summary_path = BONUS_RESULTS_DIR / "summary.csv"
    if not summary_path.exists():
        return []
    summary = pd.read_csv(summary_path, header=[0, 1], index_col=0)
    lines = [
        "", "## Bonus round 1: original vs. modified pooling (mean ± std over 3 seeds, %)", "",
        "The candidate is chosen by mean validation macro F1; only the original and the",
        "chosen candidate are scored on the test set.", "",
        "| Variant | Validation macro F1 | Test accuracy | Test macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for variant in summary.index:
        cells = [mean_std(summary, variant, column)
                 for column in ("val_macro_f1", "test_accuracy", "test_macro_f1")]
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    return lines


def round2_section() -> list[str]:
    """Bonus round 2 (3-model ensembles), if it has been run."""
    runs_path = BONUS_RESULTS_DIR / "round2_runs.csv"
    if not runs_path.exists():
        return []
    runs = pd.read_csv(runs_path)
    tested = "test_accuracy" in runs

    def cell(column):
        if column not in runs:
            return "not tested"
        return f"{100 * runs[column].mean():.2f} ± {100 * runs[column].std():.2f}"

    lines = [
        "", "## Bonus round 2: ensemble of three BERTs (mean ± std over 3 ensembles, %)", "",
        "Protocol fixed before the run: `results/bonus/round2_protocol.md`. "
        + ("The validation gate passed, so the test set was scored once." if tested
           else "The validation gate failed, so the test set was not used."), "",
        "| Model | Validation macro F1 | Test accuracy | Test macro F1 |",
        "|---|---:|---:|---:|",
        f"| Ensemble of 3 | {cell('validation_macro_f1')} | {cell('test_accuracy')} | {cell('test_macro_f1')} |",
        f"| Its members, one at a time | {cell('validation_members_macro_f1')} | "
        f"{cell('test_members_accuracy')} | {cell('test_members_macro_f1')} |",
    ]
    return lines


def bert_settings_note() -> list[str]:
    """Warn when the BERT results do not come with the settings that produced them."""
    if (BERT_RESULTS_DIR / "training_config.json").exists():
        return []
    return [
        "> **Note:** `results/bert/training_config.json` is missing, so the settings that produced",
        "> the BERT row are not recorded. Copy it from the training output folder.", "",
    ]


def build_markdown(scored: dict, figures: dict) -> str:
    header = [
        "# Test results", "",
        "Generated by `python -m evaluation.compare`. Per-class cells are precision / recall / F1 (%).", "",
    ] + bert_settings_note()
    sections = (header + results_section(scored) + [""] + confusion_section(scored)
                + curves_section(figures) + bonus_section() + round2_section())
    return "\n".join(sections) + "\n"


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    scored, figures = {}, {}
    for key, (name, results_dir) in OUR_MODELS.items():
        scored[key] = score_model(key, SHORT_NAMES[key], results_dir)
        figures[key] = plot_history(key, name, results_dir)
        status = "scored" if scored[key] else "no test_predictions.csv yet"
        print(f"{key}: {status}")

    output_path = RESULTS_DIR / "comparison.md"
    output_path.write_text(build_markdown(scored, figures), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
