# TF-IDF + MLP baseline

The baseline classifies Rotten Tomatoes reviews as negative (0) or positive (1). It uses
the same train, validation and test CSVs as BERT. The shared TF-IDF pipeline learns its
vocabulary and IDF weights from the 8,530 training reviews only, then applies that
fitted vectorizer to the 1,066 validation and 1,066 test reviews.

## Model

```text
review → TF-IDF (unigrams + bigrams, min_df 2, sublinear tf)   20,000 features
       → Linear(20000 → 128) → ReLU → Dropout(0.3)
       → Linear(128 → 2)                                         logits
```

* The first linear layer learns 128 weighted combinations of the TF-IDF features.
* ReLU lets each hidden unit activate only when its weighted sum is positive.
* Dropout (p = 0.3) spreads useful signal across hidden units during training.
* The last layer gives two logits; `CrossEntropyLoss` scores them against the true class.

Training: 10 epochs on CPU, Adam, learning rate 0.001, batch size 64, seed 42. After
every epoch it records training and validation loss and accuracy, and keeps the
checkpoint with the **lowest validation loss**, which is then scored once on the test set.

## Results

| Measure | Result |
| --- | ---: |
| Selected checkpoint | epoch 2 |
| Validation loss / accuracy at epoch 2 | 0.4517 / 78.89 % |
| Test accuracy (error rate) | 77.86 % (22.14 %) |
| Test macro F1 | 77.85 % |
| CPU training + validation time | ≈ 25 s |

Training accuracy reaches 100 % by epoch 8 while validation loss rises after epoch 2:
the model overfits (see `results/figures/baseline_mlp_loss_curve.png`). Validation accuracy
peaked at 79.55 % in epoch 1, but validation cross-entropy was lowest at epoch 2, and the
run selects by cross-entropy.

## Code

| File | Responsibility |
|---|---|
| `baseline_mlp/model.py` | the MLP architecture |
| `baseline_mlp/training.py` | batching, one epoch, training loop, checkpoint choice, test evaluation |
| `baseline_mlp/reporting.py` | writes the result files (shared metrics from `evaluation/metrics.py`) |
| `baseline_mlp/train.py` | command line: wires the pieces together |
| `baseline_mlp/tests/test_baseline.py` | tests on small synthetic data |

## Run

From the `submission` folder:

```sh
python -m baseline_mlp.train
```

It writes to `submission/results/baseline_mlp/`:

| File | Contents |
| --- | --- |
| `training_history.csv` | loss and accuracy per epoch (training curves) |
| `test_predictions.csv` | row index, true label, predicted label |
| `test_metrics.json` | accuracy, error rate, per-class precision / recall / F1, confusion matrix |
| `confusion_matrix.csv` | the confusion matrix as a table |
| `training_summary.json` | settings, selected epoch, validation scores, training time |
| `mlp.pt`, `tfidf_vectorizer.joblib` | weights and fitted vectorizer (not committed; regenerate) |
