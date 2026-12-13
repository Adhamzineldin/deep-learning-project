# Fine-tuning BERT for movie-review sentiment (Rotten Tomatoes)

We re-implement **BERT-FiT** from Sun et al. (2019), *How to Fine-Tune BERT for Text
Classification?* ([arXiv:1905.05583](https://arxiv.org/abs/1905.05583)), which fine-tunes
`bert-base-uncased` on eight datasets including IMDb movie reviews. We apply the same model
to a **different dataset of the same task**: Cornell's Rotten Tomatoes sentence polarity
dataset (10,662 short review snippets, positive / negative), and compare it with a simple
**TF-IDF + MLP baseline** trained on the same split.

## Results (test set, 1,066 reviews)

| Model | Error rate | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Paper: BERT-FiT on IMDb (Table 6) | 5.40 % | 94.60 % | – |
| Ours: BERT on Rotten Tomatoes | 11.07 % | 88.93 % | 88.93 % |
| Ours: TF-IDF + MLP baseline | 22.14 % | 77.86 % | 77.85 % |

BERT used the paper's settings (seed 42) and trained in 9.4 minutes on an RTX 4070 Laptop
GPU; three more seeds give 88.77 ± 0.54 % test accuracy. Bonus: a demo app, and two
pre-declared attempts to improve the model, each with 3 seeds: modified pooling (round 1)
and an ensemble of three BERTs (round 2). Neither beat the original on the test set, and we
report both as is. Per-class precision / recall / F1, confusion matrices, training curves and the bonus
experiment: [`submission/results/comparison.md`](submission/results/comparison.md).
What we fixed and how it changed accuracy and overfitting:
[`submission/docs/FINDINGS.md`](submission/docs/FINDINGS.md).

## Repository layout

```text
deep-learning-project/
├── README.md                  this file
├── requirements.txt           all dependencies
├── pytest.ini                 `pytest` runs every test from the repository root
├── app.py                     Streamlit demo (bonus)
├── data/
│   ├── raw/cornell_rt_polarity/rt-polaritydata.tar.gz   original dataset files
│   └── processed/rotten_tomatoes/                       train / validation / test CSVs
├── submission/
│   ├── prepare_rotten_tomatoes.py   original files → stratified 80/10/10 split (seed 42)
│   ├── project_paths.py             every folder location in one place
│   ├── preprocessing/               cleaning, TF-IDF features, BERT tokenization
│   ├── baseline_mlp/                TF-IDF + MLP baseline
│   ├── bert_fine_tune/              the paper's model
│   │   ├── config.py                all hyperparameters (paper defaults)
│   │   ├── model.py                 BERT + pooling + dropout + linear
│   │   ├── optimization.py          AdamW, layer-wise learning rates, warm-up schedule
│   │   ├── training.py              training loop, best-on-validation checkpoint
│   │   ├── train.py                 command line: train
│   │   ├── evaluate.py              command line: score the checkpoint on the test set
│   │   ├── predict.py               one-review predictions (used by the app)
│   │   ├── run_seeds.py             bonus round 1: original vs. modified pooling, 3 seeds each
│   │   ├── ensemble.py              average the probabilities of several models
│   │   └── run_ensemble.py          bonus round 2: ensembles of three BERTs
│   ├── evaluation/                  shared metrics, curves, results table
│   ├── results/                     committed metrics, predictions, curves (evidence)
│   ├── notebooks/                   EDA and preprocessing notebooks
│   └── docs/                        preprocessing, baseline and BERT write-ups
├── report/                    report, cover sheet and presentation
└── references/papers/         the paper (PDF)
```

## Setup

Tested with Python 3.14. From the repository root:

```sh
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of PyTorch. To train BERT on an NVIDIA GPU,
replace it with a CUDA build (we used CUDA 13.4 on an RTX 4070 Laptop GPU):

```sh
pip install torch==2.15.0+cu134 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.cuda.is_available())"     # should print True
```

The BERT checkpoint (~418 MB) is not in Git. Download `best_model.pt` from the
[team's Google Drive folder](https://drive.google.com/drive/folders/1f5Xi5dV6fn6tDiIuwXu-gZ8_60dV4Tkn?usp=sharing)
and place it at `submission/bert_fine_tune/best_model.pt`. It is only needed for BERT
evaluation and the demo app.

### PyCharm

1. **File → Open** the repository folder (not `submission/`).
2. **Settings → Project → Python Interpreter → Add Interpreter → Existing**, and pick
   `.venv\Scripts\python.exe` (create the venv first, as above).
3. Pick a run configuration from the dropdown at the top right and press Run:

| Run configuration | Runs |
|---|---|
| Demo app (Streamlit) | `streamlit run app.py`, then open http://localhost:8501 |
| Tests (pytest) | all tests |
| 1. Build the splits … 6. Evaluation | the steps in the table below |

The demo app must be started with `streamlit run` (the configuration does this); running
`app.py` with plain Python prints "missing ScriptRunContext" and shows nothing. Training and
testing configurations write to `submission/outputs/`, so the committed results stay unchanged.

## How to run

Run these from the **`submission`** folder (`cd submission`) unless noted.

| Step | Command | Time | Output |
|---|---|---|---|
| 0. Tests | `pytest` *(from the repository root)* | under a minute | 60 checks of data, models and metrics |
| 1. Build the splits | `python prepare_rotten_tomatoes.py` | seconds | `data/processed/rotten_tomatoes/*.csv` (already committed) |
| 2. Preprocess (optional) | `python -m preprocessing.run_preprocessing --skip-bert` | seconds | cleaned text and TF-IDF features in `artifacts/` |
| 3. Baseline | `python -m baseline_mlp.train` | ~25 s, CPU | `results/baseline_mlp/` |
| 4. Train BERT | `python -m bert_fine_tune.train --output-dir outputs/bert` | GPU; ~2.3 min per epoch on an RTX 4070 Laptop | `best_model.pt`, `training_history.csv`, config, summary, environment |
| 5. Test BERT | `python -m bert_fine_tune.evaluate` | minutes | `results/bert/` (needs the checkpoint) |
| 6. Results table + curves | `python -m evaluation.run_evaluation` | seconds | `results/evaluation_comparison.md`, `results/figures/` |
| 7. Demo app | `streamlit run app.py` *(from the repository root)* | – | http://localhost:8501 |
| Bonus, round 1 | `python -m bert_fine_tune.run_seeds` | GPU; 9 runs of step 4 | `results/bonus/runs.csv`, `summary.csv` |
| Bonus, round 2 | `python -m bert_fine_tune.run_ensemble` | GPU; 9 runs of step 4 | `results/bonus/round2_*.csv` |

After step 4, copy `best_model.pt` to `submission/bert_fine_tune/`, and copy
`training_history.csv`, `training_config.json`, `training_summary.json` and
`environment.json` to `submission/results/bert/`, so steps 5–6 use the new model and record
its settings.

Every BERT hyperparameter can be changed on the command line, for example
`python -m bert_fine_tune.train --learning-rate 3e-5 --batch-size 16 --seed 7`
(`--help` lists them all).

## Data

* Source: [Cornell sentence polarity dataset v1.0](https://www.cs.cornell.edu/people/pabo/movie-review-data/)
  (`rt-polaritydata.tar.gz`, 5,331 positive + 5,331 negative snippets), included in `data/raw/`.
* Split: stratified 80 / 10 / 10 with seed 42 → 8,530 / 1,066 / 1,066, each exactly balanced,
  with no duplicate review across splits. Both models use these same files.
* The validation set chooses the checkpoint; the test set is used once, at the end.

## Documentation

* [Dataset description (PDF)](<submission/docs/Dataset Description – Rotten Tomatoes Movie Reviews.pdf>): source, splits, quality checks, length statistics, comparison with IMDb
* [Preprocessing](submission/docs/PREPROCESSING.md): cleaning rules, tokenization, TF-IDF settings
* [Baseline](submission/docs/BASELINE_MLP.md): TF-IDF + MLP model and results
* [BERT](submission/docs/BERT_FINE_TUNING.md): model diagram, paper-vs-ours hyperparameters, bonus protocol
* [Findings](submission/docs/FINDINGS.md): what we fixed, before/after accuracy, overfitting analysis
* [Report, cover sheet and slides](report/): the written deliverables (guidelines §8)
