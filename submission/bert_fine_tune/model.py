"""BERT encoder + dropout + one linear layer (Sun et al., 2019, section 3).

    tokens -> BERT (12 layers, hidden 768) -> pooling -> dropout -> Linear(768, 2)

Pooling turns the 768-number vector of every token into one vector for the
whole review. It is a *strategy*: a small function chosen by name, so a new
pooling method can be added without changing the model class.
"""

import torch
from torch import nn
from transformers import AutoModel


def cls_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Use the last layer's [CLS] token, as the paper does (section 5.3.2)."""
    return hidden_states[:, 0, :]


def mean_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average the last layer over the real tokens, ignoring padding.

    This is our bonus modification (guidelines, section 9).
    """
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)   # (batch, seq, 1)
    token_sum = (hidden_states * mask).sum(dim=1)
    token_count = mask.sum(dim=1).clamp(min=1.0)
    return token_sum / token_count


def max_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Take each feature's largest value over the real tokens (bonus candidate)."""
    padding = (attention_mask == 0).unsqueeze(-1)                 # (batch, seq, 1)
    return hidden_states.masked_fill(padding, torch.finfo(hidden_states.dtype).min).max(dim=1).values


POOLING_STRATEGIES = {
    "cls": cls_pooling,
    "mean": mean_pooling,
    "max": max_pooling,
}


class BERTClassifier(nn.Module):
    # The attribute names ``bert``, ``dropout`` and ``classifier`` are the keys
    # stored in best_model.pt. Renaming them would stop old checkpoints loading.

    def __init__(self, model_name="bert-base-uncased", num_classes=2, dropout=0.1, pooling="cls"):
        super().__init__()
        if pooling not in POOLING_STRATEGIES:
            raise ValueError(f"pooling must be one of {sorted(POOLING_STRATEGIES)}")

        self.bert = AutoModel.from_pretrained(model_name)
        self.pool = POOLING_STRATEGIES[pooling]
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        review_vector = self.pool(outputs.last_hidden_state, attention_mask)
        return self.classifier(self.dropout(review_vector))   # raw logits


def build_model(config) -> BERTClassifier:
    return BERTClassifier(
        model_name=config.model_name,
        num_classes=config.num_classes,
        dropout=config.dropout,
        pooling=config.pooling,
    )
