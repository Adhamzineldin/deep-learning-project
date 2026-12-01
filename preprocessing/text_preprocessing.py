"""Loading, validation and light cleaning of the Rotten Tomatoes reviews.

Design rule: clean *encoding noise only*. Nothing that carries sentiment is
removed - no stopword removal (keeps "not", "no", "but", "never"), no
punctuation stripping (keeps "!" and "?"), no stemming, and contractions such
as "can't" / "won't" stay intact. Lower-casing is left to each model's own
tokenizer (bert-base-uncased and TfidfVectorizer both lower-case).

``clean_text`` uses only the standard library so it can be tested anywhere.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from pathlib import Path

SPLITS = ("train", "validation", "test")
LABELS = {0: "negative", 1: "positive"}

# Dataset/ folder at the repository root (preprocessing/ is one level down).
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "Dataset"

# Numeric HTML entities in this dataset were split by the original tokenizer,
# e.g. "can&#8217 ; t" - allow optional spaces before the semicolon.
_BROKEN_ENTITY = re.compile(r"&#(x[0-9a-fA-F]+|\d+)\s*;")

# Typographic characters mapped to the plain ASCII forms the rest of the
# dataset already uses ("can't", "--", "...", '"').
_ASCII_MAP = {
    "‘": "'", "’": "'", "‚": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "–": "-", "—": "--", "―": "--",
    "…": " ... ",
    " ": " ",
}
_ASCII_TABLE = str.maketrans(_ASCII_MAP)

# Rejoin a contraction the entity fix leaves split, e.g. "can ' t" -> "can't".
_SPLIT_CONTRACTION = re.compile(r"(\w)(?:\s+'\s*|'\s+)(t|s|re|ve|ll|d|m)\b")
_WHITESPACE = re.compile(r"\s+")


def _decode_entity(match: re.Match) -> str:
    code = match.group(1)
    value = int(code[1:], 16) if code[0] in "xX" else int(code)
    if 0x80 <= value <= 0x9F:
        return _fix_control_char(chr(value))
    try:
        return chr(value)
    except (ValueError, OverflowError):  # out-of-range entity: drop it
        return " "


def _fix_control_char(ch: str) -> str:
    """Map a C1 control char (U+0080-U+009F) to its Windows-1252 meaning.

    The source text was cp1252 decoded as latin-1, so e.g. U+0097 is really
    an em dash and U+0085 an ellipsis. Undefined code points are dropped.
    """
    try:
        return bytes([ord(ch)]).decode("cp1252")
    except UnicodeDecodeError:
        return " "


def clean_text(text) -> str:
    """Return a cleaned review, or "" when the input is missing/empty."""
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):  # numpy / pandas NaN
        return ""
    if type(text).__name__ == "NAType":  # pandas.NA
        return ""
    text = str(text)

    text = _BROKEN_ENTITY.sub(_decode_entity, text)
    text = html.unescape(text)
    text = "".join(_fix_control_char(c) if 0x80 <= ord(c) <= 0x9F else c for c in text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ASCII_TABLE)
    # Drop remaining invisible control/format characters, keep normal spaces.
    text = "".join(
        c for c in text if c.isspace() or unicodedata.category(c) not in ("Cc", "Cf")
    )
    text = _SPLIT_CONTRACTION.sub(r"\1'\2", text)
    return _WHITESPACE.sub(" ", text).strip()


def validate_and_clean(df, split_name: str = "data", verbose: bool = True):
    """Clean ``text``, then drop rows with missing/empty text or invalid labels.

    Returns a new DataFrame with columns ``text`` (cleaned), ``label`` (int)
    and ``raw_text`` (original), and a fresh 0..N-1 index. Row order is kept.
    """
    import pandas as pd

    missing_cols = {"text", "label"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"{split_name}: missing columns {sorted(missing_cols)}")

    out = pd.DataFrame({"raw_text": df["text"]})
    out["text"] = df["text"].map(clean_text)
    out["label"] = pd.to_numeric(df["label"], errors="coerce")

    empty = out["text"] == ""
    bad_label = ~out["label"].isin(list(LABELS))
    dropped = empty | bad_label
    if verbose:
        print(
            f"[{split_name}] rows={len(out)} empty/missing text={int(empty.sum())} "
            f"invalid label={int(bad_label.sum())} -> kept {int((~dropped).sum())}"
        )

    out = out.loc[~dropped].reset_index(drop=True)
    out["label"] = out["label"].astype("int64")
    return out[["text", "label", "raw_text"]]


def load_split(path, split_name: str | None = None, verbose: bool = True):
    """Read one CSV and return it validated and cleaned."""
    import pandas as pd

    path = Path(path)
    # keep_default_na=False: a review that is literally "null" or "nan" must
    # stay text; only truly empty cells count as missing.
    df = pd.read_csv(path, dtype={"text": str}, keep_default_na=False, na_values=[""])
    return validate_and_clean(df, split_name or path.stem, verbose=verbose)


def load_splits(data_dir=DEFAULT_DATA_DIR, verbose: bool = True) -> dict:
    """Load train/validation/test exactly as Member 2 saved them.

    No re-splitting and no shuffling happens here; this single function is
    the shared entry point for both the BERT and the TF-IDF pipelines.
    """
    data_dir = Path(data_dir)
    return {
        split: load_split(data_dir / f"{split}.csv", split, verbose=verbose)
        for split in SPLITS
    }
