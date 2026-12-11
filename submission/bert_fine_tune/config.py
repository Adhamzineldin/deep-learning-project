"""Every BERT hyperparameter in one place.

The defaults are the paper's fine-tuning settings (Sun et al., 2019,
sections 5.2 and 5.3). Each field can be overridden on the command line, e.g.

    python -m bert_fine_tune.train --learning-rate 3e-5 --seed 7

See docs/BERT_FINE_TUNING.md for the paper-vs-ours table and the reason for
every difference.
"""

import argparse
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class BertConfig:
    # Model
    model_name: str = "bert-base-uncased"
    num_classes: int = 2
    pooling: str = "cls"          # "cls" = paper; "mean" / "max" = bonus candidates
    dropout: float = 0.1

    # Data
    max_length: int = 128         # longest review in any split is 78 tokens, so nothing is cut
    batch_size: int = 24

    # Optimisation
    epochs: int = 4
    learning_rate: float = 2e-5
    layer_decay: float = 0.95     # each lower layer gets 0.95 x the rate above it
    warmup_proportion: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add one ``--option`` per config field, defaulting to the paper's value."""
    for field in fields(BertConfig):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=type(field.default),
            default=field.default,
            help=f"default: {field.default}",
        )


def config_from_args(args: argparse.Namespace) -> BertConfig:
    return BertConfig(**{field.name: getattr(args, field.name) for field in fields(BertConfig)})
