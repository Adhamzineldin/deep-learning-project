"""Member 4 starter for the TF-IDF sentiment classifier."""


def build_mlp(input_size: int):
    """Build a PyTorch model that maps TF-IDF rows to two sentiment logits."""
    # TODO: Import torch.nn and start with nn.Sequential.
    # Try Linear(input_size, 128), ReLU, Dropout(0.3), then Linear(128, 2).
    # Read input_size from the training feature matrix so the model also
    # works with a smaller vocabulary. The output shape is (batch_size, 2).
    # Return raw logits. CrossEntropyLoss handles normalization internally.
    raise NotImplementedError("Build the MLP in this function.")
