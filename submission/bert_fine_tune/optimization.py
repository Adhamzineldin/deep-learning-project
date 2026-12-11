"""Optimizer and learning-rate schedule from the paper (Sun et al., 2019).

1. Layer-wise decreasing learning rate (section 3, Eq. 2; section 5.3.4):
   the top encoder layer gets the base rate, and every layer below it gets
   ``layer_decay`` times the rate of the layer above. Lower layers hold more
   general language knowledge, so they are changed more gently.

       classifier head:         2e-5
       encoder layer 11 (top):  2e-5
       encoder layer 10:        2e-5 x 0.95
       ...
       encoder layer 0:         2e-5 x 0.95^11
       embeddings:              2e-5 x 0.95^12

2. Adam with weight decay 0.01, except on biases and LayerNorm weights
   (the BERT optimizer the authors use). AdamW is PyTorch's version of it.

3. "Slanted triangular" schedule: the rate rises linearly from 0 during the
   first 10% of the steps (warm-up), then falls linearly to 0.
"""

from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

ENCODER_PREFIX = "bert.encoder.layer."
EMBEDDINGS_PREFIX = "bert.embeddings."
NO_WEIGHT_DECAY = ("bias", "LayerNorm.weight")


def layer_learning_rate(parameter_name: str, base_lr: float, decay: float, num_layers: int) -> float:
    if parameter_name.startswith(ENCODER_PREFIX):
        layer = int(parameter_name[len(ENCODER_PREFIX):].split(".")[0])
        return base_lr * decay ** (num_layers - 1 - layer)
    if parameter_name.startswith(EMBEDDINGS_PREFIX):
        return base_lr * decay ** num_layers
    return base_lr  # pooler and classifier head


def parameter_groups(model, config) -> list[dict]:
    """Group the parameters that share the same learning rate and weight decay."""
    num_layers = model.bert.config.num_hidden_layers
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = layer_learning_rate(name, config.learning_rate, config.layer_decay, num_layers)
        weight_decay = 0.0 if name.endswith(NO_WEIGHT_DECAY) else config.weight_decay
        groups.setdefault((lr, weight_decay), []).append(parameter)

    return [
        {"params": params, "lr": lr, "weight_decay": weight_decay}
        for (lr, weight_decay), params in groups.items()
    ]


def build_optimizer(model, config) -> AdamW:
    # betas=(0.9, 0.999) as in the paper; eps=1e-6 as in the authors' BERT Adam.
    return AdamW(parameter_groups(model, config), betas=(0.9, 0.999), eps=1e-6)


def build_scheduler(optimizer, config, steps_per_epoch: int):
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = int(config.warmup_proportion * total_steps)
    return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
