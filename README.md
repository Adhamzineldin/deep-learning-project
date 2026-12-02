# Rotten Tomatoes sentiment classification

| Folder | Contents |
| --- | --- |
| [submission/](submission/) | Team notebooks, preprocessing code and tests, and report material |
| [data/processed/rotten_tomatoes/](data/processed/rotten_tomatoes/) | Shared training, validation, and test CSVs and dataset statistics |
| [data/raw/](data/raw/) | Original IMDb and Rotten Tomatoes dataset copies |
| [references/](references/) | Research paper, upstream BERT implementations, and pretrained checkpoint link |

The preprocessing code expects the processed CSVs in the repository layout above.
If you package the work for submission, include `data/processed/rotten_tomatoes/`
beside `submission/` so the code can load the shared splits.

## Prepare TF-IDF features

From the repository root:

```sh
cd submission
python -m pip install -r preprocessing/requirements.txt
python -m preprocessing.run_preprocessing --skip-bert
```

Generated features go to `submission/artifacts/`. See the
[preprocessing guide](submission/docs/PREPROCESSING.md) for the BERT workflow
and tests.
