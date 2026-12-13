# BERT fine-tuning

We re-implement **BERT-FiT** ("BERT + fine-tuning") from Sun, Qiu, Xu and Huang (2019),
*How to Fine-Tune BERT for Text Classification?* (arXiv:1905.05583), and apply it to the
Rotten Tomatoes movie-review snippets instead of IMDb.

## Model

```text
review text
  │  bert-base-uncased WordPiece tokenizer  →  [CLS] tokens… [SEP] + padding to 128
  ▼
input_ids, attention_mask, token_type_ids      shape (batch, 128)
  ▼
BERT-base encoder: 12 Transformer layers, hidden size 768, 12 attention heads
  ▼
last hidden layer                               shape (batch, 128, 768)
  ▼
pooling: the [CLS] vector (paper)               shape (batch, 768)
  ▼
Dropout(p = 0.1)
  ▼
Linear(768 → 2)                                 logits for negative / positive
  ▼
CrossEntropyLoss (training) or argmax (prediction)
```

Code: `bert_fine_tune/model.py`. Pooling is a small strategy table (`"cls"`, `"mean"`),
so the bonus modification changes one argument, not the model class.

## Hyperparameters: paper vs. ours

All values live in `bert_fine_tune/config.py` (`BertConfig`); each one can be changed
from the command line, e.g. `--learning-rate 3e-5`.

| Setting | Paper (§5.2, §5.3) | Ours | Why it differs |
|---|---|---|---|
| Pretrained model | BERT-base uncased | `bert-base-uncased` | – |
| Classifier input | last-layer [CLS] (§5.3.2) | last-layer [CLS] | – |
| Dropout | 0.1 | 0.1 | – |
| Optimizer | Adam, β1 = 0.9, β2 = 0.999 (BERT Adam, weight decay 0.01) | `AdamW`, β1 = 0.9, β2 = 0.999, ε = 1e-6, weight decay 0.01 (not on biases / LayerNorm) | `AdamW` is PyTorch's built-in version of BERT Adam's weight decay |
| Base learning rate | 2e-5 | 2e-5 | – |
| Layer-wise decay ξ (Eq. 2, Table 4) | 0.95 | 0.95 | – (inferred: the paper recommends ξ = 0.95 with lr 2e-5, and that row of Table 4, 5.40 %, equals BERT-FiT's IMDb result in Table 6) |
| Embeddings learning rate | Eq. 2 implies 2e-5 × 0.95¹²; the authors' code leaves them at 2e-5 | 2e-5 × 0.95¹² | we follow the paper's equation |
| Schedule | slanted triangular, warm-up proportion 0.1 | linear warm-up over the first 10 % of steps, then linear decay to 0 | same shape |
| Gradient clipping | max norm 1.0, per parameter (authors' code) | max norm 1.0 over all parameters | PyTorch's standard `clip_grad_norm_` call |
| Batch size | 24 | 24 | – |
| Epochs | 4, keep the best model on validation | 4, keep the epoch with the best validation F1 | the paper does not name the selection metric; our classes are balanced, so F1 and accuracy agree closely |
| Max sequence length | 512, head + tail truncation (128 + 382) | 128, no review truncated | our longest review is 78 tokens, 73 in the training split (IMDb averages 292), so 512 would only add padding and run ~4× slower |
| Further pre-training | separate variants (ITPT / IDPT / CDPT) | not used | we compare with the paper's plain BERT-FiT row |
| Hardware | 4 × TITAN Xp | 1 × RTX 4070 Laptop GPU (8 GB) | the GPU we have |
| Random seed | not stated | 42 (`--seed`) | guidelines §7 |

The layer-wise rates follow Eq. 2: the top encoder layer uses 2e-5, each lower layer
0.95 × the one above, and the embeddings 2e-5 × 0.95¹². We read the authors' public code
([xuyige/BERT4doc-Classification](https://github.com/xuyige/BERT4doc-Classification),
`codes/fine-tuning/optimization.py` and `run_classifier_discriminative.py`) only to confirm
the warm-up shape, the weight decay and which parameters are excluded from it; the report
says so (guidelines §11).

## Training run

From the `submission` folder, on a GPU:

```sh
python -m bert_fine_tune.train --output-dir outputs/bert
```

Then copy `best_model.pt` to `submission/bert_fine_tune/`, copy `training_history.csv`,
`training_config.json`, `training_summary.json` and `environment.json` to
`submission/results/bert/`, and run `python -m bert_fine_tune.evaluate` and
`python -m evaluation.run_evaluation`.

The committed results in `results/bert/` come from this run (paper settings, seed 42) on an
RTX 4070 Laptop GPU; see `results/comparison.md` for the numbers and
`results/figures/bert_loss_curve.png` and `bert_accuracy_curve.png` for the curves. Validation performance peaks early while
training accuracy keeps rising, so the best-on-validation checkpoint is used for the test set.

## Bonus: modified model (guidelines §9)

**Candidates** (each changes one setting of the paper's model and adds no weights):

* `mean_pooling`: average of the last layer over all real tokens (padding ignored);
* `max_pooling`: largest value of each feature over the real tokens.

**Why they might help:** Rotten Tomatoes reviews are one short sentence whose sentiment
often sits in a few words ("not quite", "too much"). Pooling over every token uses those
words directly, instead of relying on the [CLS] vector alone.

**Protocol** (`bert_fine_tune/run_seeds.py`), fixed before any run:

1. Train the original and both candidates with seeds 1, 2 and 3 on the same split; score
   the **validation** set only.
2. Choose the candidate with the highest mean validation macro F1.
3. Score the **test** set once per run, for the original and the chosen candidate only.
4. Report mean ± standard deviation for every variant, including the candidate that lost.

```sh
python -m bert_fine_tune.run_seeds --work-dir C:/bert_runs   # 9 runs, ~1.5 h on an RTX 4070
```

Results: `results/bonus/runs.csv`, `summary.csv`, and the bonus table in
`results/comparison.md`. Mean pooling won on validation (87.99 ± 0.25 vs. 87.55 ± 0.38 macro
F1) but not on the test set (88.46 ± 0.52 vs. 88.77 ± 0.54 accuracy), so we report no
improvement; see `docs/FINDINGS.md` section 5.

**Round 2** (`bert_fine_tune/run_ensemble.py`): one new candidate, an ensemble that averages
the probabilities of three BERTs trained with the paper's settings. Its rules (seeds, the
validation gate against the original's 87.55 validation macro F1, and the success criterion)
were written in `results/bonus/round2_protocol.md` and committed before any round-2
training. The ensembles passed the validation gate (87.77 vs. 87.55) but scored 88.40 ± 0.42
test accuracy against the original's 88.77 ± 0.54, so round 2 shows no improvement either;
see `docs/FINDINGS.md` section 6. We did not run on IMDb, so we make no claim about beating the
paper itself (guidelines §9).
