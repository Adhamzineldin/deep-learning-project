# Bonus round 2: protocol (declared before any round-2 run)

Written 11 December 2026, before training any round-2 model. Round 1 (pooling variants) is
reported unchanged in `runs.csv` / `summary.csv`; it did not improve the test score.

## Candidate

**Ensemble of three BERTs.** Three models are fine-tuned with the paper's unchanged settings
(`BertConfig()` defaults, [CLS] pooling) and different seeds; the ensemble predicts the class
with the highest **average softmax probability** of its three members.

Why it could help: round 1 showed that single runs differ by about ±0.5 points depending only
on the seed. Averaging several models cancels part of that seed-to-seed variance.
Cost: three times the training and prediction time of one model.

## Runs (seeds fixed now, disjoint from round 1's seeds 1–3)

| Ensemble | Member seeds |
|---|---|
| A | 11, 12, 13 |
| B | 21, 22, 23 |
| C | 31, 32, 33 |

Each member keeps its best-validation-F1 epoch, exactly like the original model.

## Comparator

Our implementation of the original model from round 1: single BERT, seeds 1, 2, 3, same
split. Validation macro F1 **87.55 ± 0.38**, test accuracy **88.77 ± 0.54**. It is not retrained or
re-scored.

## Decision rules

1. **Validation gate.** Score the three ensembles on the validation set only. The test set is
   used only if their mean validation macro F1 is **higher than 87.55**. Otherwise stop and
   report that the ensemble did not pass on validation.
2. **Test, once.** If the gate passes, score each ensemble on the test set once.
3. **Success criterion.** The ensemble counts as an improvement if its mean test accuracy over
   the three ensembles is higher than **88.77**. We report mean ± standard deviation and the
   difference either way.
4. **With and without the change.** For each ensemble we also report the mean score of its own
   three members (the same models without ensembling), on validation, and on test if the gate
   passes.

No other candidate is tried in this round, and nothing is changed after seeing any score.
