"""Member 3 - Text preprocessing and data pipelines.

Both models (TF-IDF baseline and BERT) must load their data through
``load_splits`` so they see exactly the same Train / Validation / Test rows.
"""

from .text_preprocessing import (
    DEFAULT_DATA_DIR,
    SPLITS,
    clean_text,
    load_splits,
)

__all__ = ["DEFAULT_DATA_DIR", "SPLITS", "clean_text", "load_splits"]
