"""BERT tokenization pipeline: input_ids, attention_mask, padding,
truncation and PyTorch DataLoaders for bert-base-uncased.

Typical use (Member 4 / BERT training):

    from preprocessing.bert_pipeline import build_bert_dataloaders
    loaders, info = build_bert_dataloaders(batch_size=32)
    for batch in loaders["train"]:
        out = model(**batch)          # batch has input_ids, attention_mask,
        loss = out.loss               # token_type_ids and labels
"""

from __future__ import annotations

import math

from .text_preprocessing import DEFAULT_DATA_DIR, SPLITS, load_splits

MODEL_NAME = "bert-base-uncased"
# Candidate sequence lengths; the smallest one that fits every review wins.
LENGTH_CANDIDATES = (32, 64, 128, 256, 512)
BERT_MAX_POSITIONS = 512


def get_tokenizer(model_name: str = MODEL_NAME):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def token_lengths(texts, tokenizer) -> list[int]:
    """Number of tokens per text *including* [CLS] and [SEP]."""
    enc = tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return [len(ids) for ids in enc["input_ids"]]


def length_report(lengths) -> dict:
    s = sorted(lengths)
    n = len(s)

    def pct(p):
        return s[min(n - 1, math.ceil(p / 100 * n) - 1)]

    return {
        "count": n,
        "mean": round(sum(s) / n, 2),
        "p50": pct(50),
        "p95": pct(95),
        "p99": pct(99),
        "max": s[-1],
    }


def choose_max_length(lengths, candidates=LENGTH_CANDIDATES) -> int:
    """Smallest candidate that holds the longest sequence (no truncation)."""
    longest = max(lengths)
    for c in candidates:
        if longest <= c:
            return c
    return BERT_MAX_POSITIONS


def encode_texts(texts, tokenizer, max_length: int) -> dict:
    """Tokenize, pad to ``max_length`` and truncate anything longer.

    Returns torch tensors: input_ids, attention_mask (1 = real token,
    0 = padding) and token_type_ids (all 0, single-sentence task).
    """
    return tokenizer(
        list(texts),
        add_special_tokens=True,     # [CLS] ... [SEP]
        padding="max_length",
        truncation=True,             # head truncation; see docs/PREPROCESSING.md
        max_length=max_length,
        return_attention_mask=True,
        return_token_type_ids=True,
        return_tensors="pt",
    )


class ReviewDataset:
    """torch Dataset yielding dicts ready for ``model(**batch)``."""

    def __init__(self, encodings: dict, labels):
        import torch

        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.token_type_ids = encodings["token_type_ids"]
        self.labels = torch.as_tensor(list(labels), dtype=torch.long)
        if not (len(self.input_ids) == len(self.attention_mask) == len(self.labels)):
            raise ValueError("encodings and labels have different lengths")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "token_type_ids": self.token_type_ids[idx],
            "labels": self.labels[idx],
        }


def build_bert_datasets(
    splits: dict | None = None,
    tokenizer=None,
    max_length: int | None = None,
    data_dir=DEFAULT_DATA_DIR,
    verbose: bool = True,
):
    """Encode all three splits. ``max_length=None`` measures it on the data.

    Returns (datasets, info) where info holds the tokenizer, chosen
    max_length and the token-length statistics for the documentation.
    """
    splits = splits if splits is not None else load_splits(data_dir, verbose=verbose)
    tokenizer = tokenizer or get_tokenizer()

    lengths = {s: token_lengths(splits[s]["text"], tokenizer) for s in SPLITS}
    stats = {s: length_report(lengths[s]) for s in SPLITS}
    all_lengths = [n for s in SPLITS for n in lengths[s]]
    if max_length is None:
        max_length = choose_max_length(all_lengths)
    truncated = {s: sum(n > max_length for n in lengths[s]) for s in SPLITS}

    datasets = {
        s: ReviewDataset(encode_texts(splits[s]["text"], tokenizer, max_length),
                         splits[s]["label"])
        for s in SPLITS
    }
    info = {
        "tokenizer": tokenizer,
        "max_length": max_length,
        "length_stats": stats,
        "truncated": truncated,
    }
    if verbose:
        for s in SPLITS:
            print(f"[bert:{s}] tokens {stats[s]} truncated={truncated[s]}")
        print(f"[bert] max_length = {max_length}")
    return datasets, info


def build_dataloaders(datasets: dict, batch_size: int = 32, seed: int = 42,
                      num_workers: int = 0) -> dict:
    """Train is shuffled with a seeded generator (reproducible); val/test are not."""
    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator().manual_seed(seed)
    return {
        s: DataLoader(
            datasets[s],
            batch_size=batch_size,
            shuffle=(s == "train"),
            generator=generator if s == "train" else None,
            num_workers=num_workers,
        )
        for s in SPLITS
    }


def build_bert_dataloaders(batch_size: int = 32, seed: int = 42,
                           max_length: int | None = None,
                           data_dir=DEFAULT_DATA_DIR, splits: dict | None = None,
                           verbose: bool = True):
    """One call: load splits -> tokenize -> DataLoaders."""
    datasets, info = build_bert_datasets(splits, max_length=max_length,
                                         data_dir=data_dir, verbose=verbose)
    return build_dataloaders(datasets, batch_size=batch_size, seed=seed), info


def save_encodings(datasets: dict, info: dict, out_dir) -> None:
    """Save tensors so the BERT trainer can load them without re-tokenizing."""
    from pathlib import Path

    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s, ds in datasets.items():
        torch.save(
            {
                "input_ids": ds.input_ids,
                "attention_mask": ds.attention_mask,
                "token_type_ids": ds.token_type_ids,
                "labels": ds.labels,
                "max_length": info["max_length"],
            },
            out_dir / f"bert_{s}.pt",
        )
