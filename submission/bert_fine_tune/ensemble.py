"""Combine several fine-tuned models by averaging their predicted probabilities."""

import numpy as np


def average_probabilities(member_probabilities: list) -> np.ndarray:
    """Mean of the members' (n, 2) probability arrays."""
    return np.mean(np.stack(member_probabilities), axis=0)


def ensemble_predictions(member_probabilities: list) -> np.ndarray:
    """The class with the highest average probability, for every review."""
    return average_probabilities(member_probabilities).argmax(axis=1)
