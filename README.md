
# Rotten Tomatoes sentiment classification

| Folder | Contents |
|---|---|
| `submission/` | Team notebooks, preprocessing code and tests, and report material |
| `data/processed/rotten_tomatoes/` | Shared training, validation, and test CSVs and dataset statistics |
| `data/raw/` | Cornell's original Rotten Tomatoes text archive, plus archived IMDb and Hugging Face dataset copies |
| `references/` | Research paper, upstream BERT implementations, and pretrained checkpoint link |

The preprocessing code expects the processed CSVs in the repository layout above.

If you package the work for submission, include `data/processed/rotten_tomatoes/` beside `submission/` so the code can load the shared splits.

## Regenerate the Rotten Tomatoes splits

The shared CSVs come from [Cornell's sentence polarity dataset v1.0](https://www.cs.cornell.edu/people/pabo/movie-review-data/).

The preparation script reads the positive and negative text files inside the original archive, decodes them as Latin-1, checks the cleaned reviews for empty text and duplicates, and creates balanced train, validation, and test splits using seed 42. The older dataset-description PDF documents the previous splits.

From the repository root:

```sh
python -m pip install -r submission/preprocessing/requirements.txt
python submission/prepare_rotten_tomatoes.py
```

Open the EDA notebook to explore the generated CSVs. Both models use those same files.

## Prepare TF-IDF features

```sh
cd submission
python -m preprocessing.run_preprocessing --skip-bert
```

Generated features go to `submission/artifacts/`. See the preprocessing guide for the BERT workflow and tests.

## BERT Fine-Tuning

The BERT classifier uses `bert-base-uncased` and follows the standard single-task fine-tuning approach described in Sun et al. (2019), *How to Fine-Tune BERT for Text Classification?*

### Model Configuration

| Parameter | Value |
|---|---|
| Base model | `bert-base-uncased` |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Epochs | 4 |
| Optimizer | Adam |
| Dropout | 0.1 |
| Random seed | 42 |
| Maximum sequence length | 128 |
| Scheduler | Slanted |

Training was performed using a Kaggle Tesla T4 GPU. The best checkpoint was selected based on validation F1-score.

### Training Results

The best validation F1-score was **88.24% at Epoch 2**.

| Epoch | Training Accuracy | Validation Accuracy | Validation F1 |
|---|---:|---:|---:|
| 1 | 83.34% | 87.62% | 87.71% |
| 2 | 92.98% | 87.90% | 88.24% |
| 3 | 97.19% | 87.34% | 87.51% |
| 4 | 98.41% | 86.77% | 86.93% |

Validation performance decreased after Epoch 2 while training performance continued to improve, indicating overfitting. Therefore, the best checkpoint from Epoch 2 was used for testing.

## BERT Test Evaluation

### Requirements

Install the project dependencies from the repository root:

```sh
pip install -r requirements.txt
```

### Checkpoint Setup

The trained model checkpoint is named `best_model.pt`.

**The checkpoint is not included in the GitHub repository because of its large file size (approximately 418 MB). Each team member must download it separately using the shared Google Drive link below.**

[Download BERT Model Checkpoint - Google Drive](https://drive.google.com/drive/folders/1f5Xi5dV6fn6tDiIuwXu-gZ8_60dV4Tkn?usp=sharing)

#### Steps to Download and Set Up the Checkpoint

1. Open the [Google Drive folder](https://drive.google.com/drive/folders/1f5Xi5dV6fn6tDiIuwXu-gZ8_60dV4Tkn?usp=sharing).
2. Download the `best_model.pt` file to your computer.
3. Open your local project folder.
4. Navigate to `submission/bert_fine_tune/`.
5. Place the downloaded `best_model.pt` file directly inside that folder.

The final project structure should look like this:

```text
deep-learning-project/
│
├── submission/
│   └── bert_fine_tune/
│       ├── best_model.pt
│       ├── model.py
│       ├── train_bert.py
│       ├── training.py
│       └── test_model.py
│
├── data/
│   └── processed/
│       └── rotten_tomatoes/
│
├── app.py
└── requirements.txt
```

**Important:** Make sure the checkpoint filename is exactly `best_model.pt`, and do not place it inside another folder.

To verify that the checkpoint is in the correct location, run this command from the repository root:

```powershell
Test-Path submission\bert_fine_tune\best_model.pt
```

The expected output is:

```text
True
```

Each team member needs to download the checkpoint only once. There is no need to train the model again to run the evaluation.

### Run Evaluation

From the repository root, run:

```sh
python submission/bert_fine_tune/test_model.py
```

The script automatically loads the test CSV, tokenizer, BERT model, and checkpoint, then evaluates the model on the test set.

Evaluation outputs are saved to:

```text
submission/bert_fine_tune/evaluation/
```

Generated files:

- `test_metrics.txt`
- `confusion_matrix.csv`
- `test_predictions.csv`

### Test Results

| Metric | Score |
|---|---:|
| Accuracy | 87.05% |
| Precision | 85.08% |
| Recall | 89.87% |
| F1-score | 87.41% |

Confusion Matrix:

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 449 | 84 |
| Positive | 54 | 479 |

## Run the Sentiment Classification App

The project includes a Streamlit app that uses the trained BERT model to predict the sentiment of a movie review.

Make sure the checkpoint is downloaded from the shared Google Drive folder and placed at:

```text
submission/bert_fine_tune/best_model.pt
```

From the repository root, run:

```sh
streamlit run app.py
```

Open the local URL displayed in the terminal (usually `http://localhost:8501`).

Enter a movie review to get:

- Predicted sentiment: Positive or Negative
- Model confidence score

The app runs on CPU or CUDA if a compatible GPU environment is available.

## Project Dependencies

Install the shared dependencies from the repository root:

```sh
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA environment. The evaluation script and Streamlit app can also run on CPU.
