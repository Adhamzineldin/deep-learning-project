"""Run the full Member 3 pipeline and save the outputs for the model owners.

    python -m preprocessing.run_preprocessing                # both pipelines
    python -m preprocessing.run_preprocessing --skip-bert    # TF-IDF only
    python -m preprocessing.run_preprocessing --out artifacts --batch-size 32

Outputs (in --out, default ./artifacts):
    bert_{train,validation,test}.pt        input_ids / attention_mask / labels
    tfidf_X_{split}.npz, tfidf_y_{split}.npy, tfidf_vectorizer.joblib
    clean_{split}.csv                      cleaned text actually fed to both models
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .text_preprocessing import DEFAULT_DATA_DIR, SPLITS, load_splits


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out", default="artifacts")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=None,
                   help="default: measured on the data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-bert", action="store_true")
    p.add_argument("--skip-tfidf", action="store_true")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("== 1. Load + validate + clean (shared by both models)")
    splits = load_splits(args.data_dir)
    for s in SPLITS:
        splits[s][["text", "label"]].to_csv(out / f"clean_{s}.csv", index=False)

    if not args.skip_tfidf:
        from .tfidf_pipeline import build_tfidf_features, save_tfidf

        print("\n== 2. TF-IDF pipeline (fit on train only)")
        feats = build_tfidf_features(splits)
        save_tfidf(feats, out)

    if not args.skip_bert:
        from .bert_pipeline import build_bert_datasets, build_dataloaders, save_encodings

        print("\n== 3. BERT tokenization pipeline")
        datasets, info = build_bert_datasets(splits, max_length=args.max_length)
        loaders = build_dataloaders(datasets, batch_size=args.batch_size, seed=args.seed)
        batch = next(iter(loaders["train"]))
        print("[bert] first train batch:",
              {k: tuple(v.shape) for k, v in batch.items()})
        print("[bert] decoded example:",
              info["tokenizer"].decode(datasets["train"][0]["input_ids"],
                                       skip_special_tokens=True))
        save_encodings(datasets, info, out)

    print(f"\nSaved outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
