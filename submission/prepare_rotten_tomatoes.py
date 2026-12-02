"""Generate the shared CSV splits and statistics from Cornell's text archive."""

import argparse
import tarfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing.text_preprocessing import DEFAULT_DATA_DIR, SPLITS, validate_and_clean

DEFAULT_ARCHIVE = (
    DEFAULT_DATA_DIR.parents[1] / "raw" / "cornell_rt_polarity"
    / "rt-polaritydata.tar.gz"
)
SEED = 42
HELD_OUT_SIZE = 2132


def read_cornell(archive_path: Path) -> pd.DataFrame:
    """Read one review per line and label it using the source filename."""
    rows = []
    with tarfile.open(archive_path, "r:gz") as archive:
        for suffix, label in (("neg", 0), ("pos", 1)):
            member = archive.getmember(f"rt-polaritydata/rt-polarity.{suffix}")
            with archive.extractfile(member) as source:
                rows.extend(
                    (line.decode("latin-1").strip(" \t\r\n"), label) for line in source
                )
    return pd.DataFrame(rows, columns=["text", "label"])


def describe_split(name: str, frame: pd.DataFrame, cleaned: pd.DataFrame) -> dict:
    counts = frame["label"].value_counts()
    lengths = frame["text"].str.split().str.len().describe()
    return {
        "split": name,
        "samples": len(frame),
        "negative_count": counts[0],
        "positive_count": counts[1],
        "negative_percentage": 100 * counts[0] / len(frame),
        "positive_percentage": 100 * counts[1] / len(frame),
        "word_count_mean": lengths["mean"],
        "word_count_std": lengths["std"],
        "word_count_min": int(lengths["min"]),
        "word_count_25_percentile": lengths["25%"],
        "word_count_median": lengths["50%"],
        "word_count_75_percentile": lengths["75%"],
        "word_count_max": int(lengths["max"]),
        "missing_text": int(frame["text"].isna().sum()),
        "missing_label": int(frame["label"].isna().sum()),
        "empty_reviews": int(frame["text"].str.strip().eq("").sum()),
        "within_split_duplicates": int(cleaned["text"].duplicated().sum()),
        # The entire cleaned corpus was checked for duplicates before splitting.
        "cross_split_duplicates": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    data = read_cornell(args.archive)
    if data["label"].value_counts().to_dict() != {0: 5331, 1: 5331}:
        raise ValueError("Expected 5,331 snippets per class in Cornell v1.0.")
    cleaned = validate_and_clean(data, "Cornell v1.0")
    if len(cleaned) != len(data) or cleaned["text"].duplicated().any():
        raise ValueError("Expected unique, nonempty snippets after cleaning.")

    # Stratify both steps so each split keeps Cornell's balanced classes.
    train, held_out = train_test_split(
        data, test_size=HELD_OUT_SIZE, stratify=data["label"], random_state=SEED
    )
    validation, test = train_test_split(
        held_out, test_size=0.5, stratify=held_out["label"], random_state=SEED
    )

    args.out.mkdir(parents=True, exist_ok=True)
    statistics = []
    for name, frame in zip(SPLITS, (train, validation, test)):
        frame.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
        statistics.append(describe_split(name, frame, cleaned.loc[frame.index]))
        print(f"{name}: {len(frame):,} snippets")
    pd.DataFrame(statistics).to_csv(
        args.out / "dataset_statistics.csv", index=False, lineterminator="\n",
        float_format="%.6f",
    )


if __name__ == "__main__":
    main()
