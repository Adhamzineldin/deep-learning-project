"""Predict the sentiment of one review (used by the Streamlit demo).

``SentimentPredictor`` is a *facade*: the app only calls ``predict(text)``
and does not need to know about tokenizers, tensors or devices.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from bert_fine_tune.checkpoints import load_weights, require_checkpoint
from bert_fine_tune.config import BertConfig
from bert_fine_tune.model import build_model
from bert_fine_tune.reproducibility import pick_device
from preprocessing.bert_pipeline import encode_texts, get_tokenizer
from preprocessing.text_preprocessing import LABELS, clean_text


@dataclass
class Prediction:
    label: str          # "positive" or "negative"
    confidence: float   # probability of that label, 0..1


class SentimentPredictor:
    def __init__(self, model, tokenizer, device, max_length: int):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, config: BertConfig = BertConfig()):
        require_checkpoint(checkpoint)
        device = pick_device()
        model = build_model(config)
        load_weights(model, checkpoint, device)
        return cls(model, get_tokenizer(config.model_name), device, config.max_length)

    @torch.no_grad()
    def predict(self, text: str) -> Prediction:
        # Same cleaning as the training data, so the model sees the same kind of text.
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("The review is empty.")

        encoding = encode_texts([cleaned], self.tokenizer, self.max_length)
        inputs = {name: tensor.to(self.device) for name, tensor in encoding.items()}
        probabilities = torch.softmax(self.model(**inputs), dim=1)[0]

        label_id = int(probabilities.argmax())
        return Prediction(label=LABELS[label_id], confidence=float(probabilities[label_id]))
