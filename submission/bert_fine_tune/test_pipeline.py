
import sys
from pathlib import Path
import torch
from preprocessing.bert_pipeline import build_bert_dataloaders

SUBMISSION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUBMISSION_DIR))


print("Building BERT DataLoaders...")

loaders, info = build_bert_dataloaders(
    batch_size=16,
    seed=42,
    verbose=True
)

print("\nDataset sizes:")
for split, loader in loaders.items():
    print(f"{split}: {len(loader.dataset)} samples")

print("\nSelected max_length:", info["max_length"])
print("Truncated reviews:", info["truncated"])

batch = next(iter(loaders["train"]))

print("\nBatch shapes:")
for key, value in batch.items():
    print(f"{key}: {value.shape}, dtype={value.dtype}")

print("\nLabels in first batch:")
print(torch.unique(batch["labels"]))

print("\nAttention mask example:")
print(batch["attention_mask"][0])

print("\nPipeline test completed successfully!")
