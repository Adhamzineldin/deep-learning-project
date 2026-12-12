"""DataLoaders for BERT, built by the shared preprocessing pipeline."""

from preprocessing.bert_pipeline import build_bert_dataloaders


def load_dataloaders(config, verbose: bool = False) -> dict:
    """Return {"train", "validation", "test"} DataLoaders.

    Only the training loader is shuffled, with a generator seeded by
    ``config.seed`` so the batch order is reproducible.
    """
    loaders, _ = build_bert_dataloaders(
        batch_size=config.batch_size,
        seed=config.seed,
        max_length=config.max_length,
        verbose=verbose,
    )
    return loaders
