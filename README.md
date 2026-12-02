# Rotten Tomatoes sentiment classification

| Folder | Contents |
| --- | --- |
| [submission/](submission/) | Team notebooks, preprocessing code and tests, and report material |
| [data/processed/rotten_tomatoes/](data/processed/rotten_tomatoes/) | Shared training, validation, and test CSVs and dataset statistics |
| [data/raw/](data/raw/) | Cornell's original Rotten Tomatoes text archive, plus archived IMDb and Hugging Face dataset copies |
| [references/](references/) | Research paper, upstream BERT implementations, and pretrained checkpoint link |

The preprocessing code expects the processed CSVs in the repository layout above.
If you package the work for submission, include `data/processed/rotten_tomatoes/`
beside `submission/` so the code can load the shared splits.

## Regenerate the Rotten Tomatoes splits

The shared CSVs come from [Cornell's sentence polarity dataset v1.0](https://www.cs.cornell.edu/people/pabo/movie-review-data/).
The preparation script reads the positive and negative text files inside the
original archive, decodes them as Latin-1, checks the cleaned reviews for empty
text and duplicates, and creates balanced train, validation, and test splits
using seed 42. The older dataset-description PDF documents the previous splits.

From the repository root:

```sh
python -m pip install -r submission/preprocessing/requirements.txt
python submission/prepare_rotten_tomatoes.py
```

Open [the EDA notebook](submission/notebooks/Deep_Learning_Project.ipynb) to
explore the generated CSVs. Both models use those same files.

## Prepare TF-IDF features

```sh
cd submission
python -m preprocessing.run_preprocessing --skip-bert
```

Generated features go to `submission/artifacts/`. See the
[preprocessing guide](submission/docs/PREPROCESSING.md) for the BERT workflow
and tests.
