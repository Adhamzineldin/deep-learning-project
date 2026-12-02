# Member 4 TF-IDF + MLP baseline

The baseline classifies Rotten Tomatoes reviews as negative (0) or positive
(1). It uses the same train, validation, and test CSVs as BERT. The shared
TF-IDF pipeline learns its vocabulary and IDF weights from the 8,530 training
reviews. It then applies that fitted vectorizer to the 1,066 validation
reviews and 1,066 test reviews.

The vectorizer uses word unigrams and bigrams, a minimum document frequency
of two, and sublinear term frequency. It produces up to 20,000 features.
The first linear layer learns 128 weighted combinations of these features.
ReLU lets each hidden unit activate when its weighted sum is positive.
Dropout with probability 0.3 encourages the network to distribute useful
signals across hidden units during training. The final linear layer turns
those activations into two logits, which cross-entropy uses to score the
prediction against the true class.

The model trains for 10 epochs on CPU with Adam, a learning rate of 0.001,
batch size 64, and seed 42. It records training and validation loss and
accuracy every epoch. The run selects the checkpoint with the lowest
validation loss and evaluates that checkpoint on the test split.

## Results

These results use the stratified splits generated from Cornell's original
sentence polarity dataset v1.0.

| Measure | Result |
| --- | ---: |
| Selected checkpoint | Epoch 2 |
| Validation loss at epoch 2 | 0.4517 |
| Validation accuracy at epoch 2 | 78.89% |
| Test loss | 0.4809 |
| Test accuracy | 77.86% |
| Test macro F1 | 77.85% |
| CPU training and validation time | 10.3 s |

Training accuracy reached 100% by epoch 8 while validation loss increased
after epoch 2. The gap indicates overfitting. Validation accuracy peaked at
79.55% in epoch 1, while validation cross-entropy was lowest in epoch 2.
The run selected the checkpoint by cross-entropy.

## Code structure

The baseline implementation lives in `submission/adham_baseline/`:

- `model.py`: MLP architecture.
- `training.py`: batch processing, epoch training, checkpoint selection and evaluation.
- `reporting.py`: metrics, reports and artifact serialization.
- `cli.py`: argument parsing and orchestration.
- `tests/test_baseline.py`: synthetic regression tests.

The original `adham_train_baseline.py` command and `adham_mlp.py` imports
remain available as compatibility entry points. Run the regression tests
from the repository root:

```sh
cd submission
python -m pytest adham_baseline/tests -q
```

## Reproduce the run

Run this from the repository root with the project's Python environment active.

```sh
python submission/adham_train_baseline.py
```

The script writes the following files to `submission/artifacts/adham_baseline/`.

| File | Contents |
| --- | --- |
| `adham_training_log.csv` | Per-epoch training and validation loss and accuracy |
| `adham_mlp.pt` | Selected MLP weights |
| `adham_tfidf.joblib` | Fitted TF-IDF vectorizer needed to reproduce predictions |
| `adham_test_predictions.csv` | Test row index, true label, and predicted label |
| `adham_results.json` | Training settings and duration, selected epoch, and test metrics |

The prediction CSV and training log are the handoff for Member 6. These
generated files are Git-ignored, so share them directly or regenerate them
using the command above.
