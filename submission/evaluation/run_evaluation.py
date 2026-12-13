"""Run the complete evaluation pipeline for MLP and BERT."""

from pathlib import Path

from .metrics import classification_metrics
from .compare import load_predictions, validate_test_sets, build_comparison, save_comparison
from .plots import plot_confusion_matrix, plot_training_curves


def main():
    # Locate project results
    evaluation_dir = Path(__file__).resolve().parent
    results_dir = evaluation_dir.parent / "results"
    figures_dir = results_dir / "figures"

    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("STARTING MODEL EVALUATION")
    print("=" * 60)

    # 1. Load actual test predictions
    mlp_df = load_predictions(results_dir, "baseline_mlp")
    bert_df = load_predictions(results_dir, "bert")

    # 2. Verify that both models used the same test samples
    validate_test_sets(mlp_df, bert_df)

    # 3. Calculate metrics from actual predictions
    models = {
        "baseline_mlp": mlp_df,
        "bert": bert_df,
    }

    model_metrics = {}

    for model_name, df in models.items():
        metrics = classification_metrics(
            df["y_true"].tolist(),
            df["y_pred"].tolist()
        )

        model_metrics[model_name] = metrics

        print(f"\n{model_name.upper()} METRICS")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Error Rate: {metrics['error_rate']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")

    # 4. Generate confusion matrix plots
    print("\nGenerating confusion matrix plots...")

    for model_name, metrics in model_metrics.items():
        plot_confusion_matrix(
            metrics,
            model_name,
            figures_dir
        )

    # 5. Generate training curves
    print("\nGenerating training curves...")

    plot_training_curves(
        results_dir / "baseline_mlp" / "training_history.csv",
        "baseline_mlp",
        figures_dir
    )

    plot_training_curves(
        results_dir / "bert" / "training_history.csv",
        "bert",
        figures_dir
    )

    # 6. Generate final comparison report
    print("\nGenerating model comparison...")

    comparison = build_comparison(results_dir)
    csv_path, md_path = save_comparison(comparison, results_dir)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nComparison CSV: {csv_path}")
    print(f"Comparison Report: {md_path}")
    print(f"Figures Directory: {figures_dir}")


if __name__ == "__main__":
    main()