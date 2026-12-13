# Test results

Per-class cells are precision / recall / F1 (%). `python -m evaluation.run_evaluation` regenerates
the two-model table (`evaluation_comparison.md`) and the figures from the saved predictions.

| Model | Error rate | Accuracy | Macro F1 | Negative P / R / F1 | Positive P / R / F1 |
|---|---:|---:|---:|---:|---:|
| Paper: BERT-FiT on IMDb (Sun et al., 2019, Table 6) | 5.40% | 94.60% | – | – | – |
| Ours: BERT fine-tuned on Rotten Tomatoes | 11.07% | 88.93% | 88.93% | 89.2 / 88.6 / 88.9 | 88.6 / 89.3 / 89.0 |
| Ours: TF-IDF + MLP baseline on Rotten Tomatoes | 22.14% | 77.86% | 77.85% | 76.9 / 79.7 / 78.3 | 78.9 / 76.0 / 77.4 |

## Confusion matrices (rows = actual, columns = predicted)

**Ours: BERT fine-tuned on Rotten Tomatoes**

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 472 | 61 |
| Actual positive | 57 | 476 |

**Ours: TF-IDF + MLP baseline on Rotten Tomatoes**

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 425 | 108 |
| Actual positive | 128 | 405 |

## Training curves

![BERT loss](figures/bert_loss_curve.png)
![BERT accuracy](figures/bert_accuracy_curve.png)
![TF-IDF + MLP loss](figures/baseline_mlp_loss_curve.png)
![TF-IDF + MLP accuracy](figures/baseline_mlp_accuracy_curve.png)

## Bonus round 1: original vs. modified pooling (mean ± std over 3 seeds, %)

The candidate is chosen by mean validation macro F1; only the original and the
chosen candidate are scored on the test set.

| Variant | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| max_pooling | 87.90 ± 0.33 | not tested | not tested |
| mean_pooling | 87.99 ± 0.25 | 88.46 ± 0.52 | 88.46 ± 0.52 |
| original | 87.55 ± 0.38 | 88.77 ± 0.54 | 88.77 ± 0.54 |

## Bonus round 2: ensemble of three BERTs (mean ± std over 3 ensembles, %)

Protocol fixed before the run: `results/bonus/round2_protocol.md`. The validation gate passed, so the test set was scored once.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Ensemble of 3 | 87.77 ± 0.42 | 88.40 ± 0.42 | 88.40 ± 0.42 |
| Its members, one at a time | 87.98 ± 0.17 | 88.40 ± 0.11 | 88.40 ± 0.11 |
