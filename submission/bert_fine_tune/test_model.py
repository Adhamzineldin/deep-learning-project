
import sys
import csv
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader

# Project paths
SUBMISSION_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SUBMISSION_DIR.parent
sys.path.insert(0, str(SUBMISSION_DIR))

from preprocessing.text_preprocessing import (
    DEFAULT_DATA_DIR,
    clean_text,
)
from preprocessing.bert_pipeline import (
    get_tokenizer,
    encode_texts,
    ReviewDataset,
)
from bert_fine_tune.model import BERTClassifier


CHECKPOINT_PATH = Path(__file__).resolve().parent / "best_model.pt"
TEST_PATH = DEFAULT_DATA_DIR / "test.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "evaluation"

BATCH_SIZE = 16
MAX_LENGTH = 128
SEED = 42


def load_test_csv(path):
    """Load and clean test data without pandas."""
    texts = []
    labels = []

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            text = clean_text(row.get("text", ""))

            try:
                label = int(row.get("label", ""))
            except (ValueError, TypeError):
                continue

            if text and label in (0, 1):
                texts.append(text)
                labels.append(label)

    if not texts:
        raise ValueError("No valid test samples found.")

    return texts, labels


def calculate_metrics(actual, predicted):
    """Calculate binary classification metrics without sklearn."""

    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))

    accuracy = (tp + tn) / len(actual)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return accuracy, precision, recall, f1, tn, fp, fn, tp


def main():
    torch.manual_seed(SEED)

    print("Checking files...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print("\nLoading test CSV...")
    texts, labels = load_test_csv(TEST_PATH)

    print("Test samples:", len(texts))
    print("Label distribution:", Counter(labels))

    print("\nLoading tokenizer...")
    tokenizer = get_tokenizer()

    print("Tokenizing test data...")
    encodings = encode_texts(
        texts,
        tokenizer,
        max_length=MAX_LENGTH
    )

    dataset = ReviewDataset(encodings, labels)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nLoading BERT model...")
    model = BERTClassifier(
        model_name="bert-base-uncased",
        num_classes=2,
        dropout=0.1
    )

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()


    print("\nRunning evaluation...")

    predictions = []
    actual = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            batch_predictions = torch.argmax(logits, dim=1)

            predictions.extend(batch_predictions.cpu().tolist())
            actual.extend(batch["labels"].tolist())

    accuracy, precision, recall, f1, tn, fp, fn, tp = (
        calculate_metrics(actual, predictions)
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nConfusion Matrix:")
    print("                 Predicted")
    print(f"                 Negative  Positive")
    print(f"Actual Negative     {tn:4d}      {fp:4d}")
    print(f"Actual Positive     {fn:4d}      {tp:4d}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        RESULTS_DIR / "test_metrics.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-score: {f1:.4f}\n")
        f.write(f"TN: {tn}\nFP: {fp}\nFN: {fn}\nTP: {tp}\n")

    with open(
        RESULTS_DIR / "confusion_matrix.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["Actual/Predicted", "Negative", "Positive"])
        writer.writerow(["Negative", tn, fp])
        writer.writerow(["Positive", fn, tp])

    with open(
        RESULTS_DIR / "test_predictions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["actual_label", "predicted_label"])
        writer.writerows(zip(actual, predictions))

    print("\nResults saved to:", RESULTS_DIR)
    print("Evaluation completed successfully!")


if __name__ == "__main__":
    main()
