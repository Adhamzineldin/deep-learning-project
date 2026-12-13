# Findings: what we fixed, what changed, and what it means

This log records the problems we found in the project, what we changed, and the measured
effect on accuracy and overfitting. Every number comes from a file in `submission/results/`
or from the git history; nothing is estimated.

## 1. Problems found during the review (11 December)

| Problem | Why it mattered | Fix |
|---|---|---|
| BERT trained with plain Adam at a constant learning rate, batch size 16, no warm-up, no layer-wise learning rates, no weight decay, no gradient clipping | Guidelines §7: "same layers and settings" as the paper. The README also wrongly claimed a slanted schedule. | Implemented the paper's settings (`bert_fine_tune/config.py`, `optimization.py`) and retrained |
| No confusion matrix for the baseline; positive-class P/R/F1 only for BERT; no error rate | Guidelines §7 requires accuracy, confusion matrix, per-class P/R/F1 and the paper's metric | Shared `evaluation/metrics.py` for both models |
| No training curves | Guidelines §7 | `evaluation/plots.py`, `results/figures/` |
| No root `requirements.txt` | Guidelines §8 | Added, pinned to tested versions |
| Bonus experiment would have scored the test set on every run | Guidelines §9: choose the change on validation, use the test set once | Two-phase `run_seeds.py`: validation for all, test only for the original + chosen candidate |
| Scripts named `test_*.py` that were not tests; one crashed on import | pytest collected them; confusing | Renamed / removed |
| Demo app skipped the text cleaning used in training | Train/serve mismatch | `SentimentPredictor` applies `clean_text` |
| PyTorch in `.venv` was the CPU build | Could not train on the local RTX 4070 | Installed `torch 2.15.0+cu134` |

## 2. BERT before and after the fix (seed 42, same split)

| Setting | Old run (5 Dec, Kaggle T4) | New run (11 Dec, RTX 4070 Laptop) |
|---|---|---|
| Optimizer | Adam, constant LR 2e-5 | AdamW, weight decay 0.01 (not on bias / LayerNorm) |
| LR schedule | none | warm-up over 10% of steps, then linear decay to 0 |
| Layer-wise LR | none | ξ = 0.95 per layer (embeddings 2e-5 × 0.95¹²) |
| Gradient clipping | none | max norm 1.0 |
| Batch size | 16 | 24 |
| Training time | not recorded | 9.4 min (4 epochs × ~140 s) |

Per-epoch scores (validation F1 picks the checkpoint):

| Epoch | Old train acc | Old val acc | Old val F1 | New train acc | New val acc | New val F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 83.34% | 87.62% | 87.71% | 78.96% | 86.21% | 86.12% |
| 2 | 92.98% | 87.90% | **88.24%** | 90.22% | 88.56% | **88.49%** |
| 3 | 97.19% | 87.34% | 87.51% | 94.94% | 87.80% | 87.74% |
| 4 | 98.41% | 86.77% | 86.93% | 97.05% | 87.62% | 87.80% |

Test set (used once, with the epoch-2 checkpoint in both runs):

| | Accuracy | Error rate | Macro F1 | Confusion matrix [[TN FP] [FN TP]] |
|---|---:|---:|---:|---|
| Old run | 87.05% | 12.95% | 87.04% | [[449 84] [54 479]] |
| **New run (paper settings)** | **88.93%** | **11.07%** | **88.93%** | [[472 61] [57 476]] |

## 3. What we can and cannot conclude

* **Accuracy went up by 1.88 points on the test set**, and the errors became balanced: the
  old model over-predicted "positive" (84 false positives vs 54 false negatives); the new
  one makes 61 vs 57.
* **The validation gain is much smaller (+0.25 F1 points).** Several settings changed at
  once and each model was trained with one seed, so we cannot say which change caused the
  gain, or how much of it is seed-to-seed luck. With 1,066 test reviews, one review is
  0.09 points. The three seeded runs of the original model in the bonus experiment
  (section 5) measure that spread: ± 0.54 points, so the 1.88-point gain is well outside it.
* What the paper's settings are designed to do, and what we see:
  * the **warm-up** avoids large, destructive updates to the pretrained weights in the first
    steps (epoch 1 trains more gently: 78.96% vs 83.34% train accuracy);
  * **lower learning rates for lower layers** keep BERT's general language knowledge
    (paper §5.3.3–5.3.4, catastrophic forgetting);
  * the **decay to zero** makes the last epochs change the weights less.

## 4. Overfitting

With seed 42, BERT overfits after epoch 2 in both runs: training accuracy keeps rising while
validation loss rises (new run: 0.307 → 0.309 → 0.387 → 0.465). With other seeds the
best validation epoch can come later (section 5).
It is milder with the paper's settings:

| | Train − validation accuracy at epoch 4 | Validation accuracy lost from epoch 2 to 4 |
|---|---:|---:|
| Old run | 11.64 points | 1.13 points |
| New run | 9.43 points | 0.94 points |

What protects the final model from overfitting:

1. **Checkpoint selection on validation** (the paper's "save the best model on the
   validation set"). The test set is scored with the epoch-2 weights, before the
   overfitting sets in; the test set never influences the choice.
2. Dropout 0.1, weight decay 0.01, the decaying learning rate and lower rates for lower
   layers slow down memorisation.

The baseline overfits much more: 100% training accuracy by epoch 8 while validation loss
rises from epoch 2 (`results/figures/baseline_mlp_loss_curve.png`). It is also protected by
keeping its lowest-validation-loss epoch.

Why so early? The dataset is small (8,530 one-sentence reviews) and BERT has 110 M
parameters, so it can memorise the training set within a few epochs. The paper's 4-epoch
cap with best-on-validation selection is exactly the guard for this.

## 5. Bonus experiment (3 seeds per variant)

Paper's settings, seeds 1, 2 and 3, same split (`results/bonus/runs.csv`, `summary.csv`).
Mean ± standard deviation:

| Variant | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Original ([CLS] pooling, the paper) | 87.55 ± 0.38 | **88.77 ± 0.54** | 88.77 ± 0.54 |
| Mean pooling | **87.99 ± 0.25** (chosen) | 88.46 ± 0.52 | 88.46 ± 0.52 |
| Max pooling | 87.90 ± 0.33 | not tested | not tested |

* Mean pooling had the best validation score, so it was chosen, and it was the only
  candidate scored on the test set.
* **On the test set it did not beat the original** (−0.31 points, inside one standard
  deviation). We therefore report **no improvement for round 1**, and we did not re-pick
  among the round-1 candidates after seeing these scores.
* Instead we ran a separate **round 2** with one new candidate whose rules were written and
  committed before any round-2 training (section 6).

### What the three seeds tell us about section 3

* The original model's test accuracy with seeds 1, 2 and 3 is 89.40%, 88.46% and 88.46%
  (mean 88.77 ± 0.54); seed 42 gave 88.93%. The old run's 87.05% lies about three standard
  deviations below this mean. So **the gain from following the paper's settings is real**,
  not seed luck.
* With seeds 1–3 the best validation epoch was mostly **epoch 4**; seed 42 peaked at
  epoch 2. Where overfitting starts depends on the seed. This is one more reason to pick the
  checkpoint on validation instead of fixing the number of epochs.

## 6. Bonus round 2: ensemble of three BERTs

Protocol: `results/bonus/round2_protocol.md`, committed (git `f8920e8`) before any round-2
model was trained. Three ensembles (seeds 11–13, 21–23, 31–33), each averaging the
probabilities of three BERTs trained with the paper's settings. The test set is used only if
the mean validation macro F1 beats the original's 87.55.

Results (`results/bonus/round2_runs.csv`, `round2_summary.csv`), mean ± std over the three
ensembles:

| Model | Validation macro F1 | Test accuracy |
|---|---:|---:|
| Original (round 1, seeds 1–3) | 87.55 ± 0.38 | **88.77 ± 0.54** |
| Ensemble of 3 BERTs | 87.77 ± 0.42 | 88.40 ± 0.42 |
| The same members, one at a time | 87.98 ± 0.17 | 88.40 ± 0.11 |

* The ensembles beat the original on validation (87.77 > 87.55), so the gate passed and the
  test set was scored once.
* **On the test set the ensemble did not beat the original** (−0.38 points) and was no better
  than its own members (88.40 vs. 88.40). By the success criterion fixed in the protocol,
  **round 2 shows no improvement either.**
* Why averaging did not help here: the members are the same model trained on the same data,
  so they agree on most reviews and make the same mistakes. On validation the ensemble was
  even slightly below its members' average (87.77 vs. 87.98).

### Bonus conclusion

Neither pre-declared modification (round 1: pooling; round 2: ensembling) improved on our
implementation of the paper's model, and we report both honestly. The bonus that counts is
the demo app (`app.py`). What the two rounds do show: over 13 independently seeded runs of
the original model (seed 42, seeds 1–3 and the nine ensemble members) its test accuracy
averages 88.5%, so our reported 88.93% (seed 42) is a typical run, not a lucky one.
