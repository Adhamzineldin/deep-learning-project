"""Fine-tune BERT on the Rotten Tomatoes training split (needs a GPU).

From the ``submission`` folder:

    python -m bert_fine_tune.train                      # paper settings
    python -m bert_fine_tune.train --seed 7 --pooling mean
    python -m bert_fine_tune.train --output-dir outputs/run1

Writes to the output folder (default: $OUTPUT_DIR, else ./outputs):
    best_model.pt            weights of the epoch with the best validation F1
    training_history.csv     loss / accuracy / F1 per epoch (for the curves)
    training_config.json     the exact settings used
    training_summary.json    best epoch, best validation F1, training time
    environment.json         GPU, torch and CUDA versions
"""

import argparse
import os
import sys
from pathlib import Path

# Also allow ``python submission/bert_fine_tune/train.py`` (e.g. on Colab/Kaggle):
# make the ``submission`` folder importable the same way ``python -m`` would.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from bert_fine_tune.config import BertConfig, add_config_arguments, config_from_args
from bert_fine_tune.data import load_dataloaders
from bert_fine_tune.model import build_model
from bert_fine_tune.reproducibility import pick_device, set_seed
from bert_fine_tune.training import TrainingResult, fit
from bert_fine_tune.utils import write_json


def parse_args(argv=None) -> tuple[BertConfig, Path]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "outputs")))
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    return config_from_args(args), args.output_dir


def describe_device(device) -> dict:
    """Print and return the hardware the run used (saved as environment.json)."""
    environment = {"device": device.type, "torch": torch.__version__, "cuda": torch.version.cuda}
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(0)
        environment["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        print(f"GPU: {environment['gpu']} ({environment['gpu_memory_gb']} GB)")
    else:
        print("WARNING: no GPU found; training on CPU will be very slow.")
    return environment


def print_summary(result: TrainingResult) -> None:
    print("\nTraining finished.")
    print(f"Best epoch: {result.best_epoch} | best validation F1: {result.best_val_f1:.4f}")
    print(f"Training time: {result.training_seconds / 60:.1f} minutes")
    print(f"Best weights: {result.checkpoint_path}")


def run_training(config: BertConfig, output_dir: Path) -> TrainingResult:
    """Seed -> data -> model -> fit. Also used by the bonus seed runner."""
    set_seed(config.seed)
    device = pick_device()

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(describe_device(device), output_dir / "environment.json")
    write_json(config.to_dict(), output_dir / "training_config.json")

    loaders = load_dataloaders(config, verbose=True)
    model = build_model(config)
    return fit(model, loaders, config, device, output_dir)


def main(argv=None) -> None:
    config, output_dir = parse_args(argv)
    print("Settings:", config.to_dict())
    print_summary(run_training(config, output_dir))


if __name__ == "__main__":
    main()
