"""Folder locations shared by every part of the project.

Keeping them in one module means a folder can move without hunting for
hard-coded paths in many files.
"""

from pathlib import Path

SUBMISSION_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SUBMISSION_DIR.parent

DATA_DIR = PROJECT_DIR / "data" / "processed" / "rotten_tomatoes"

# Small result files (metrics, predictions, training curves) that are
# committed to Git as evidence for the report.
RESULTS_DIR = SUBMISSION_DIR / "results"
BERT_RESULTS_DIR = RESULTS_DIR / "bert"
BASELINE_RESULTS_DIR = RESULTS_DIR / "baseline_mlp"
BONUS_RESULTS_DIR = RESULTS_DIR / "bonus"
FIGURES_DIR = RESULTS_DIR / "figures"

# The fine-tuned BERT weights (~418 MB) are shared through Google Drive,
# not Git. Download them to this path.
BERT_CHECKPOINT = SUBMISSION_DIR / "bert_fine_tune" / "best_model.pt"
