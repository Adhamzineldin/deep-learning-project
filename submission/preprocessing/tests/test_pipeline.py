"""Checks for the Member 3 data pipeline. Run from the repo root:

    pytest preprocessing/tests -v

Cleaning tests need only the standard library; the rest skip themselves when
pandas / scikit-learn / torch / transformers are missing. BERT tests download
the bert-base-uncased tokenizer (~230 KB) on first run.
"""

from __future__ import annotations

import pytest

from preprocessing.text_preprocessing import SPLITS, clean_text

EXPECTED_ROWS = {"train": 8530, "validation": 1066, "test": 1066}


# ---------------------------------------------------------------- cleaning

@pytest.mark.parametrize("raw, expected", [
    ("can&#8217 ; t do it", "can't do it"),          # broken entity in data
    ("ambition&#133 ; whole", "ambition ... whole"),  # cp1252 ellipsis entity
    ("it&#x2019;s fine", "it's fine"),
    ("bad \x97 really", "bad -- really"),             # cp1252 em dash
    ("tale \x96 as", "tale - as"),                    # cp1252 en dash
    ("great \x91what", "great 'what"),
    ("you don' t know", "you don't know"),            # split contraction
    ("  not   good !  ", "not good !"),
])
def test_clean_text_fixes_encoding_noise(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize("text", [
    "i don't like it ?",
    "it's not good , but never boring !",
    "no , this won't work",
])
def test_clean_text_keeps_sentiment_words(text):
    assert clean_text(text) == text


@pytest.mark.parametrize("missing", [None, float("nan"), "", "   ", "\t\n"])
def test_clean_text_missing_becomes_empty(missing):
    assert clean_text(missing) == ""


def test_literal_nan_text_is_not_treated_as_missing():
    assert clean_text("nan") == "nan"


# ---------------------------------------------------------------- loading

@pytest.fixture(scope="session")
def splits():
    pytest.importorskip("pandas")
    from preprocessing.text_preprocessing import load_splits

    return load_splits(verbose=False)


def test_split_sizes_match_member2(splits):
    assert {s: len(splits[s]) for s in SPLITS} == EXPECTED_ROWS


def test_labels_binary_and_balanced(splits):
    for s in SPLITS:
        counts = splits[s]["label"].value_counts().to_dict()
        assert set(counts) == {0, 1}
        assert counts[0] == counts[1] == EXPECTED_ROWS[s] // 2


def test_no_empty_text_after_cleaning(splits):
    for s in SPLITS:
        assert (splits[s]["text"].str.strip() != "").all()


def test_no_overlap_between_splits(splits):
    texts = {s: set(splits[s]["text"]) for s in SPLITS}
    assert not texts["train"] & texts["validation"]
    assert not texts["train"] & texts["test"]
    assert not texts["validation"] & texts["test"]


def test_row_order_is_preserved(splits):
    import pandas as pd

    from preprocessing.text_preprocessing import DEFAULT_DATA_DIR

    raw = pd.read_csv(DEFAULT_DATA_DIR / "train.csv", keep_default_na=False)
    assert (splits["train"]["raw_text"] == raw["text"]).all()
    assert (splits["train"]["label"].to_numpy() == raw["label"].to_numpy()).all()


def test_missing_rows_are_dropped(tmp_path):
    pytest.importorskip("pandas")
    from preprocessing.text_preprocessing import load_split

    f = tmp_path / "toy.csv"
    f.write_text('text,label\ngood film,1\n,0\n"   ",1\nnan,0\nbad,7\nnull,1\n',
                 encoding="utf-8")
    df = load_split(f, verbose=False)
    assert df["text"].tolist() == ["good film", "nan", "null"]
    assert df["label"].tolist() == [1, 0, 1]


# ---------------------------------------------------------------- TF-IDF

@pytest.fixture(scope="session")
def tfidf(splits):
    pytest.importorskip("sklearn")
    from preprocessing.tfidf_pipeline import build_tfidf_features

    return build_tfidf_features(splits, verbose=False)


def test_tfidf_shapes(tfidf):
    width = tfidf["X"]["train"].shape[1]
    for s in SPLITS:
        assert tfidf["X"][s].shape == (EXPECTED_ROWS[s], width)
        assert len(tfidf["y"][s]) == EXPECTED_ROWS[s]


def test_tfidf_keeps_negations_and_punctuation(tfidf):
    vocab = tfidf["vectorizer"].vocabulary_
    # Bigrams such as "too much" must appear in at least two training reviews.
    for term in ["not", "no", "can't", "isn't", "!", "?", "too much", "not quite"]:
        assert term in vocab, term


def test_tfidf_fitted_on_train_only(splits, tfidf):
    import numpy as np

    from preprocessing.tfidf_pipeline import make_vectorizer

    train_only = make_vectorizer().fit(splits["train"]["text"])
    assert train_only.vocabulary_ == tfidf["vectorizer"].vocabulary_
    np.testing.assert_array_equal(train_only.idf_, tfidf["vectorizer"].idf_)


# ---------------------------------------------------------------- BERT

def test_bert_max_length_uses_only_training_text():
    from preprocessing.bert_pipeline import build_bert_datasets

    pytest.importorskip("torch")

    def tokenizer(texts, max_length=None, **kwargs):
        lengths = [len(text.split()) + 2 for text in texts]
        if max_length is None:
            return {"input_ids": [[1] * length for length in lengths]}
        return {
            key: [[0] * max_length for _ in texts]
            for key in ("input_ids", "attention_mask", "token_type_ids")
        }

    splits = {
        "train": {"text": ["short review"], "label": [0]},
        "validation": {"text": ["long " * 80], "label": [1]},
        "test": {"text": ["long " * 120], "label": [1]},
    }
    _, info = build_bert_datasets(splits, tokenizer=tokenizer, verbose=False)
    assert info["max_length"] == 32
    assert info["truncated"] == {"train": 0, "validation": 1, "test": 1}

@pytest.fixture(scope="session")
def bert(splits):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from preprocessing.bert_pipeline import build_bert_datasets

    return build_bert_datasets(splits, verbose=False)


def test_bert_no_review_truncated(bert):
    _, info = bert
    assert info["truncated"] == {s: 0 for s in SPLITS}
    assert info["max_length"] in (32, 64, 128)


def test_bert_tensor_shapes(bert):
    datasets, info = bert
    for s in SPLITS:
        ds = datasets[s]
        assert tuple(ds.input_ids.shape) == (EXPECTED_ROWS[s], info["max_length"])
        assert ds.attention_mask.shape == ds.input_ids.shape
        assert len(ds.labels) == EXPECTED_ROWS[s]


def test_attention_mask_marks_padding(bert):
    datasets, info = bert
    pad_id = info["tokenizer"].pad_token_id
    for s in SPLITS:
        ds = datasets[s]
        assert ((ds.input_ids != pad_id).long() == ds.attention_mask).all()


def test_special_tokens_present(bert):
    import torch

    datasets, info = bert
    tok = info["tokenizer"]
    ids = datasets["train"].input_ids
    assert (ids[:, 0] == tok.cls_token_id).all()
    lengths = datasets["train"].attention_mask.sum(dim=1)
    last_real = ids[torch.arange(len(ids)), lengths - 1]
    assert (last_real == tok.sep_token_id).all()


def test_decode_round_trip(splits, bert):
    datasets, info = bert
    tok = info["tokenizer"]
    import unicodedata

    def norm(t):
        # uncased tokenizer: compare lower-cased, whitespace-insensitive and
        # accent-insensitive (bert-base-uncased strips accents).
        t = "".join(c for c in unicodedata.normalize("NFD", t.lower())
                    if unicodedata.category(c) != "Mn")
        return "".join(t.split())

    for i in range(20):
        decoded = tok.decode(datasets["test"][i]["input_ids"], skip_special_tokens=True)
        original = splits["test"]["text"][i]
        assert norm(decoded) == norm(original), (decoded, original)


def test_labels_identical_for_both_models(splits, tfidf, bert):
    datasets, _ = bert
    for s in SPLITS:
        assert (datasets[s].labels.numpy() == tfidf["y"][s]).all()
        assert (tfidf["y"][s] == splits[s]["label"].to_numpy()).all()


def test_dataloaders(bert):
    from preprocessing.bert_pipeline import build_dataloaders

    datasets, info = bert
    a = build_dataloaders(datasets, batch_size=16, seed=0)
    b = build_dataloaders(datasets, batch_size=16, seed=0)
    batch = next(iter(a["train"]))
    assert set(batch) == {"input_ids", "attention_mask", "token_type_ids", "labels"}
    assert tuple(batch["input_ids"].shape) == (16, info["max_length"])
    # same seed -> same first-epoch order (one iter() per loader: each new
    # iter() is a new epoch and advances the shared generator)
    other = next(iter(b["train"]))
    assert (batch["labels"] == other["labels"]).all()
    assert (batch["input_ids"] == other["input_ids"]).all()
    # val/test are not shuffled: first batch == first rows
    first_val = next(iter(a["validation"]))
    assert (first_val["labels"] == datasets["validation"].labels[:16]).all()
    assert sum(len(x["labels"]) for x in a["test"]) == EXPECTED_ROWS["test"]
