"""TF-IDF preprocessing pipeline for the baseline (TF-IDF + MLP) model.

The vectorizer is fitted on the TRAIN split only and then used to transform
validation and test, so no information from those splits leaks into the
vocabulary or IDF weights.

Typical use (baseline model):

    from preprocessing.tfidf_pipeline import build_tfidf_features
    feats = build_tfidf_features()
    X_train, y_train = feats["X"]["train"], feats["y"]["train"]
"""

from __future__ import annotations

from .text_preprocessing import DEFAULT_DATA_DIR, SPLITS, load_splits

# Keep words *with* their apostrophe so negations survive: "can't", "won't",
# "doesn't" stay whole tokens. scikit-learn's default pattern (\b\w\w+\b)
# would turn "can't" into "can" and "won't" into "won", flipping meaning.
# "!" and "?" are kept as tokens because they carry sentiment.
TOKEN_PATTERN = r"(?u)\w[\w']*|[!?]"

DEFAULT_TFIDF_PARAMS = dict(
    lowercase=True,
    token_pattern=TOKEN_PATTERN,
    stop_words=None,       # never drop "not", "no", "but", "never" ...
    ngram_range=(1, 2),    # bigrams capture "not quite", "too much"
    min_df=2,              # ignore terms seen in only one training review
    max_df=1.0,
    max_features=20000,    # keeps the MLP input size manageable
    sublinear_tf=True,
    strip_accents=None,
)


def make_vectorizer(**overrides):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    params = {**DEFAULT_TFIDF_PARAMS, "dtype": np.float32, **overrides}
    return TfidfVectorizer(**params)


def build_tfidf_features(splits: dict | None = None, data_dir=DEFAULT_DATA_DIR,
                         verbose: bool = True, **vectorizer_overrides) -> dict:
    """Fit on train, transform all splits.

    Returns {"vectorizer", "X": {split: sparse matrix}, "y": {split: ndarray}}.
    """
    splits = splits if splits is not None else load_splits(data_dir, verbose=verbose)
    vectorizer = make_vectorizer(**vectorizer_overrides)

    X = {"train": vectorizer.fit_transform(splits["train"]["text"])}
    for s in SPLITS:
        if s != "train":
            X[s] = vectorizer.transform(splits[s]["text"])
    y = {s: splits[s]["label"].to_numpy() for s in SPLITS}

    if verbose:
        print(f"[tfidf] vocabulary size = {len(vectorizer.vocabulary_)}")
        for s in SPLITS:
            print(f"[tfidf:{s}] X shape = {X[s].shape}, nnz = {X[s].nnz}")
    return {"vectorizer": vectorizer, "X": X, "y": y}


def save_tfidf(features: dict, out_dir) -> None:
    """Save sparse matrices, labels and the fitted vectorizer."""
    from pathlib import Path

    import joblib
    import numpy as np
    from scipy import sparse

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        sparse.save_npz(out_dir / f"tfidf_X_{s}.npz", features["X"][s])
        np.save(out_dir / f"tfidf_y_{s}.npy", features["y"][s])
    joblib.dump(features["vectorizer"], out_dir / "tfidf_vectorizer.joblib")
