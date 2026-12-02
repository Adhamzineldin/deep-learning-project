"""Member 4 starter. Run from submission/ with python adham_train_baseline.py."""

from preprocessing.tfidf_pipeline import build_tfidf_features


def main():
    # Member 3's pipeline uses the shared splits and fits TF-IDF on train only.
    features = build_tfidf_features()
    X, y = features["X"], features["y"]
    X_train, y_train = X["train"], y["train"]
    X_val, y_val = X["validation"], y["validation"]
    print(f"Train: {X_train.shape}, {len(y_train)} labels")
    print(f"Validation: {X_val.shape}, {len(y_val)} labels")

    # TODO 1: Set a seed (try 42) and call build_mlp(X_train.shape[1])
    # from adham_mlp.py. Start with CrossEntropyLoss and Adam at lr=0.001.

    # TODO 2: Run one training batch (try 64 rows). Slice the sparse matrix
    # before calling .toarray(), then make float32 inputs and long labels.
    # Compute logits and loss, clear gradients, backpropagate, and step Adam.

    # TODO 3: Finish one epoch using shuffled training indices. Track loss
    # weighted by batch size and count correct predictions with argmax.
    # For validation, switch to model.eval() and use torch.no_grad().
    # Log epoch, train_loss, train_accuracy, val_loss, and val_accuracy.

    # TODO 4: Repeat across epochs and record training time. Save the model
    # state with the lowest validation loss and save features["vectorizer"]
    # alongside it. Write the epoch logs as a CSV for Member 6.

    # TODO 5: Reload the best checkpoint and predict X["test"] in row order.
    # Write row_index, y_true (from y["test"]), and y_pred to a CSV.
    # Report test accuracy, training time, and your final hyperparameters.


if __name__ == "__main__":
    main()
