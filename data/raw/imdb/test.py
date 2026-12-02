from pathlib import Path

from datasets import load_from_disk

dataset = load_from_disk(str(Path(__file__).resolve().parent / "imdb_dataset"))

# See available splits
print(dataset)

# Access training data
train = dataset["train"]

print("Training samples:", len(train))
print("Columns:", train.column_names)

# Read first review
print("Review:", train[0]["text"])
print("Sentiment:", train[0]["label"])

# 0 = Negative, 1 = Positive
