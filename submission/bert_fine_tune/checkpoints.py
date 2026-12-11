"""Saving and loading the model weights (``best_model.pt``)."""

from pathlib import Path

import torch


def save_weights(model, path: Path) -> None:
    """Save only the weights (no optimizer state) to keep the file small.

    The file is written under a temporary name first, so an interrupted save
    never leaves a broken checkpoint behind.
    """
    temporary_path = path.with_suffix(".tmp")
    weights = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save(weights, temporary_path)
    temporary_path.replace(path)


def require_checkpoint(path: Path) -> None:
    """Fail early, before spending time building the model."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Download best_model.pt from the team's Google Drive folder (see README)."
        )


def load_weights(model, path: Path, device) -> None:
    require_checkpoint(path)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()
