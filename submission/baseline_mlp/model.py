"""The baseline MLP for classifying Rotten Tomatoes reviews."""

# PyTorch's nn layers define computations and store the weights training updates.
from torch import nn

HIDDEN_SIZE = 128
DROPOUT_RATE = 0.3


def build_mlp(input_size: int) -> nn.Sequential:
    """Build a PyTorch model that maps TF-IDF rows to two sentiment logits."""
    # Each of the 128 hidden units learns its own weighted sum of the input
    # features plus a bias. A unit can learn to respond to a combination of
    # words and phrases because each feature can increase or decrease its score.
    hidden_layer = nn.Linear(input_size, HIDDEN_SIZE)

    # ReLU keeps positive scores and sets negative ones to zero. Each unit can
    # now activate only when its weighted sum crosses zero. This nonlinearity
    # lets the network learn decision boundaries beyond a single straight cut.
    activation = nn.ReLU()

    # During training, randomly zero each hidden activation with probability
    # 0.3. This encourages the model to spread useful signals across units.
    # model.eval() disables dropout so predictions use every hidden unit.
    dropout = nn.Dropout(p=DROPOUT_RATE)

    # Learn two weighted sums of the hidden activations, one for each class
    # (0 = negative, 1 = positive). Keep these scores as raw logits because
    # CrossEntropyLoss computes the log-probabilities internally.
    output_layer = nn.Linear(HIDDEN_SIZE, 2)

    # Sequential passes each layer's output to the next. A batch enters with
    # shape (batch_size, input_size) and leaves with shape (batch_size, 2).
    return nn.Sequential(hidden_layer, activation, dropout, output_layer)
