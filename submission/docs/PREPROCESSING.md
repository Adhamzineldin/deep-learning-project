# Preprocessing and Data Pipeline (Member 3)

The `preprocessing/` package turns Member 2's split files in
`data/processed/rotten_tomatoes/` into ready-to-train inputs for both models:

* **Baseline:** TF-IDF features → MLP
* **Main model:** fine-tuned `bert-base-uncased`

| File | Purpose |
|---|---|
| `text_preprocessing.py` | Load, validate and clean the three splits (shared by both models) |
| `bert_pipeline.py` | BERT tokenization, `input_ids` / `attention_mask`, padding, truncation, DataLoaders |
| `tfidf_pipeline.py` | TF-IDF vectorizer fitted on train only |
| `run_preprocessing.py` | Runs everything and saves the outputs to `artifacts/` |
| `tests/test_pipeline.py` | Pipeline checks (run before any training) |
| `Member3_Preprocessing.ipynb` | Colab notebook: install, test, run, usage examples |

## 1. Quick start

From the repository root (locally or in Colab), enter the submission folder:

```bash
cd submission
pip install -r preprocessing/requirements.txt
pytest preprocessing/tests -v                 # check the pipeline first
python -m preprocessing.run_preprocessing     # writes artifacts/
```

**For the BERT model owner:**

```python
from preprocessing.bert_pipeline import build_bert_dataloaders

loaders, info = build_bert_dataloaders(batch_size=32, seed=42)
for batch in loaders["train"]:
    batch = {k: v.to(device) for k, v in batch.items()}
    out = model(**batch)        # BertForSequenceClassification
    out.loss.backward()
```

Each batch is a dict containing `input_ids`, `attention_mask`, `token_type_ids`
and `labels`. `info["max_length"]` is the sequence length that was used.

**For the baseline model owner:**

```python
from preprocessing.tfidf_pipeline import build_tfidf_features

feats = build_tfidf_features()
X_train, y_train = feats["X"]["train"], feats["y"]["train"]   # scipy sparse, numpy
X_val,   y_val   = feats["X"]["validation"], feats["y"]["validation"]
X_test,  y_test  = feats["X"]["test"], feats["y"]["test"]
```

## 2. Same splits for both models

Both pipelines read their data through one function, `load_splits()`. It:

* reads the three CSVs exactly as Member 2 saved them,
* **never re-splits, re-shuffles or de-duplicates across splits**, and keeps the
  row order,
* applies the same cleaning to every split.

So the BERT model and the TF-IDF baseline are trained, tuned and tested on
exactly the same reviews with the same labels. The tests check this row by row
(`test_labels_identical_for_both_models`, `test_row_order_is_preserved`).

| Split | Rows | Negative | Positive |
|---|---|---|---|
| Train | 8,530 | 4,265 | 4,265 |
| Validation | 1,066 | 533 | 533 |
| Test | 1,066 | 533 | 533 |

## 3. Missing and empty records

Member 2's checks found no missing labels, no missing or empty text and no
duplicates. The pipeline still guards against them so it won't break if the
data changes:

* A text cell that is truly empty, or becomes empty after cleaning, is dropped.
* A label that is not 0 or 1 is dropped.
* The number of dropped rows is printed for every split.
* CSVs are read with `keep_default_na=False`, so a review that is literally the
  word `nan` or `null` stays as text instead of being treated as missing.

On the current data **no rows are dropped**. The tests confirm 8,530 / 1,066 /
1,066.

## 4. Text cleaning: what we change and what we keep

The dataset is already lower-cased and tokenized (`a taut , intelligent
psychological drama .`). So cleaning only fixes **encoding noise**. We found
three kinds in the data:

| Problem found in the data | Example (raw → cleaned) | Rows |
|---|---|---|
| Windows-1252 control characters (dashes, ellipsis, quotes) | `songs \x97 a few` → `songs -- a few` | 72 |
| Broken HTML entities (space before `;`) | `can&#8217 ; t do` → `can't do` | 2 |
| Contraction split by a space | `don' t know` → `don't know` | 1 |

The cleaner also normalises Unicode (NFC), turns curly quotes and dashes into
their ASCII forms, removes invisible control characters, and collapses repeated
whitespace. In total **75 of 10,662 reviews** change, and every change is one
of the fixes above.

**Deliberately NOT done**, because it would remove sentiment information:

* **No stopword removal.** *not, no, but, never, too, very* flip or strengthen
  sentiment.
* **No punctuation removal.** `!` and `?` carry tone (88 and 180 uses in train).
* **No stemming or lemmatization.** BERT has its own WordPiece vocabulary, and
  *disappointing* and *disappoint* can carry different strength.
* **Contractions are not split or expanded.** `can't`, `won't`, `isn't` stay
  whole.
* **No manual lower-casing.** Both `bert-base-uncased` and `TfidfVectorizer`
  lower-case internally, so it would add nothing.

## 5. BERT tokenization pipeline

* **Tokenizer:** `bert-base-uncased` (fast WordPiece tokenizer). It
  lower-cases, strips accents, and adds `[CLS]` at the start and `[SEP]` at the
  end.
* **`input_ids`:** WordPiece token ids, padded with `[PAD]` (id 0) up to
  `max_length`.
* **`attention_mask`:** 1 for real tokens and 0 for padding, so BERT ignores
  the padding.
* **`token_type_ids`:** all 0, because each input is a single sentence.
* **Padding:** `padding="max_length"`, so every sequence in every split has
  the same length.
* **Truncation:** `truncation=True` (keep the head). The paper (Sun et al.,
  2019) found head+tail truncation best for IMDb reviews longer than 512
  tokens. Our snippets are at most 59 words, so **no review is truncated**.
  `test_bert_no_review_truncated` checks this.
* **Choosing `max_length`:** we don't guess. The pipeline tokenizes all three
  splits, finds the longest review in tokens (including `[CLS]` and `[SEP]`),
  and picks the smallest value from 32 / 64 / 128 / 256 / 512 that fits it.
  Using 512 like the paper would cost 4× the memory and compute of 128, all of
  it spent on padding for these short reviews.

Measured BERT token lengths, including `[CLS]` and `[SEP]` (printed by
`run_preprocessing`):

| Split | mean | median | p95 | p99 | max |
|---|---|---|---|---|---|
| Train | 27.4 | 27 | 47 | 56 | 78 |
| Validation | 27.3 | 27 | 49 | 55 | 72 |
| Test | 27.7 | 27 | 48 | 57 | 67 |

Chosen `max_length`: **128**. The longest review has 78 tokens, which is more
than 64, so 128 is the smallest candidate that fits. **Reviews truncated: 0**
in every split.

### DataLoaders

| | Train | Validation | Test |
|---|---|---|---|
| Shuffle | yes (seeded `torch.Generator`, default seed 42) | no | no |
| Default batch size | 32 | 32 | 32 |

The seeded generator makes the training order reproducible between runs. Each
epoch still gets a different shuffle, and the whole sequence of epochs repeats
exactly when the loaders are rebuilt with the same seed. The
paper used a batch size of 24. 32 fits easily on a Colab T4 at this sequence
length, and `batch_size` can be changed.

## 6. TF-IDF pipeline (baseline)

| Setting | Value | Why |
|---|---|---|
| `token_pattern` | `(?u)\w[\w']*\|[!?]` | Keeps `can't`, `won't`, `doesn't` whole, and keeps `!` and `?`. scikit-learn's default pattern turns `can't` into `can` and `won't` into `won`, which loses the negation. |
| `stop_words` | `None` | Keeps *not*, *no*, *but*, *never*. |
| `ngram_range` | (1, 2) | Bigrams capture phrases like *not quite*, *too much*, *too long*, *too bad*. Phrases must appear in at least 2 training reviews (`min_df`); *not good* is in only 1, so it is filtered out. |
| `min_df` | 2 | Ignores terms that appear in only one training review (noise, typos). |
| `max_features` | 20,000 | Keeps the MLP input layer a manageable size. |
| `sublinear_tf` | True | Uses 1 + log(tf), so repeated words don't dominate. |
| `lowercase` | True | |
| dtype | float32 | Half the memory of float64, and it matches PyTorch's default. |

Result: **20,000 features** (the cap is reached; about 25,000 terms appear in at
least 2 training reviews). Matrix shapes are train (8530, 20000), validation
(1066, 20000) and test (1066, 20000).

**No data leakage:** the vectorizer's vocabulary and IDF weights come **only
from the training split**. Validation and test are only transformed with it.
`test_tfidf_fitted_on_train_only` checks this.

The output is a `scipy.sparse` matrix. scikit-learn's `MLPClassifier` accepts it
directly. For a PyTorch MLP, use `X.toarray()` per batch, or `torch.sparse`.

## 7. Saved outputs (`artifacts/`)

`python -m preprocessing.run_preprocessing` writes these files, so the model
owners don't need to re-run preprocessing. The folder is git-ignored because
it can be regenerated.

| File | Contents |
|---|---|
| `clean_{split}.csv` | The cleaned text and labels that both models see |
| `bert_{split}.pt` | `input_ids`, `attention_mask`, `token_type_ids`, `labels`, `max_length` (load with `torch.load`) |
| `tfidf_X_{split}.npz`, `tfidf_y_{split}.npy` | TF-IDF features and labels (load with `scipy.sparse.load_npz` and `numpy.load`) |
| `tfidf_vectorizer.joblib` | The fitted vectorizer (for predicting on new text) |

## 8. Pipeline tests

`pytest preprocessing/tests -v` checks:

* **Cleaning:** encoding fixes, sentiment words kept, and missing values
  handled.
* **Splits:** 8,530 / 1,066 / 1,066 rows, labels only 0/1 and balanced, no
  empty text, no overlap between splits, and the original row order kept.
* **TF-IDF:** shapes are consistent, negations and `!`/`?` are in the
  vocabulary, and the vectorizer was fitted on train only.
* **BERT:** tensor shapes, `attention_mask` is 0 exactly on padding, `[CLS]`
  and `[SEP]` are in the right places, decoding gives back the original text,
  and no review is truncated.
* **Both models:** identical labels in identical order for each split.
* **DataLoaders:** batch keys and shapes, the same seed giving the same
  first-epoch order, unshuffled val/test, and every test row is covered.
