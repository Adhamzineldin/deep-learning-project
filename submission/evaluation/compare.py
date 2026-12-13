
"""Compare BERT and TF-IDF + MLP using their actual test predictions."""

from pathlib import Path

import pandas as pd

from .metrics import classification_metrics


MODELS = {
    "baseline_mlp": "TF-IDF + MLP",
    "bert": "BERT"
}


def load_predictions(results_dir, model_name):
    """Load and validate a model's saved test predictions."""

    path = Path(results_dir) / model_name / "test_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")

    df = pd.read_csv(path)

    required = {"row_index", "y_true", "y_pred"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{path} must contain columns: {sorted(required)}"
        )

    if df.empty:
        raise ValueError(f"Predictions file is empty: {path}")

    if df[list(required)].isnull().any().any():
        raise ValueError(f"Missing values found in {path}")

    if df["row_index"].duplicated().any():
        raise ValueError(f"Duplicate row_index found in {path}")

    return df.sort_values("row_index").reset_index(drop=True)


def validate_test_sets(mlp_df, bert_df):
    """Ensure both models were evaluated on identical test samples."""

    if not mlp_df["row_index"].equals(bert_df["row_index"]):
        raise ValueError("MLP and BERT have different test sample indices.")

    if not mlp_df["y_true"].equals(bert_df["y_true"]):
        raise ValueError("MLP and BERT have different true labels.")

    print("Test-set validation passed.")
    print(f"Both models evaluated on {len(mlp_df)} identical samples.")


def build_comparison(results_dir):
    """Calculate fresh metrics and build a comparison table."""

    mlp_df = load_predictions(results_dir, "baseline_mlp")
    bert_df = load_predictions(results_dir, "bert")

    validate_test_sets(mlp_df, bert_df)

    mlp_metrics = classification_metrics(
        mlp_df["y_true"].tolist(),
        mlp_df["y_pred"].tolist()
    )

    bert_metrics = classification_metrics(
        bert_df["y_true"].tolist(),
        bert_df["y_pred"].tolist()
    )

    rows = []

    for key, display_name in MODELS.items():
        metrics = mlp_metrics if key == "baseline_mlp" else bert_metrics

        rows.append({
            "Model": display_name,
            "Samples": metrics["samples"],
            "Accuracy": metrics["accuracy"],
            "Error Rate": metrics["error_rate"],
            "Macro Precision": sum(
                values["precision"]
                for values in metrics["per_class"].values()
            ) / 2,
            "Macro Recall": sum(
                values["recall"]
                for values in metrics["per_class"].values()
            ) / 2,
            "Macro F1": metrics["macro_f1"],
            "Negative F1": metrics["per_class"]["negative"]["f1"],
            "Positive F1": metrics["per_class"]["positive"]["f1"]
        })

    return pd.DataFrame(rows)


def save_comparison(comparison, results_dir):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "evaluation_comparison.csv"
    md_path = results_dir / "evaluation_comparison.md"

    # Save comparison as CSV
    comparison.to_csv(csv_path, index=False)

    # Build Markdown table without requiring tabulate
    headers = list(comparison.columns)

    lines = [
        "# Model Evaluation Comparison",
        "",
        "Both models were evaluated on the same verified test samples.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in comparison.iterrows():
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return csv_path, md_path


def main():
    """Run the complete model comparison."""

    results_dir = Path(__file__).resolve().parents[1] / "results"

    comparison = build_comparison(results_dir)

    csv_path, md_path = save_comparison(comparison, results_dir)

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved report: {md_path}")


if __name__ == "__main__":
    main()
