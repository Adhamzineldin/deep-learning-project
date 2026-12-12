"""Checks for the BERT code that run on CPU in seconds.

Instead of the real 110M-parameter BERT, a tiny randomly initialised BERT
(2 layers, hidden size 32) is saved to a temporary folder and loaded through
the same ``AutoModel.from_pretrained`` call, so the real code paths run.
"""

import argparse

import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer, BertModel
from transformers import BertConfig as HFBertConfig

from bert_fine_tune.checkpoints import load_weights
from bert_fine_tune.config import BertConfig, add_config_arguments, config_from_args
from bert_fine_tune.model import BERTClassifier, build_model, mean_pooling
from bert_fine_tune.optimization import build_optimizer, build_scheduler, layer_learning_rate
from bert_fine_tune.training import fit
from preprocessing.bert_pipeline import ReviewDataset

VOCAB_SIZE = 30522  # same as bert-base-uncased, so the real tokenizer works
SEQ_LEN = 12


@pytest.fixture(scope="module")
def tiny_bert_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny_bert")
    torch.manual_seed(0)
    BertModel(HFBertConfig(
        vocab_size=VOCAB_SIZE, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=64, max_position_embeddings=64,
    )).save_pretrained(folder)
    # The real bert-base-uncased tokenizer, so the predictor test uses real text.
    AutoTokenizer.from_pretrained("bert-base-uncased").save_pretrained(folder)
    return str(folder)


def tiny_config(model_dir, **changes) -> BertConfig:
    settings = dict(model_name=model_dir, max_length=SEQ_LEN, batch_size=4, epochs=2,
                    learning_rate=1e-3, seed=0)
    settings.update(changes)
    return BertConfig(**settings)


def fake_loaders(batch_size=4, size=16):
    """Reviews whose label is written in the first token, so the task is learnable."""
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(size) % 2
    input_ids = torch.randint(1000, 2000, (size, SEQ_LEN), generator=generator)
    input_ids[:, 0] = 101                    # [CLS]
    input_ids[:, 1] = 2000 + labels          # the "sentiment word"
    encodings = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "token_type_ids": torch.zeros_like(input_ids),
    }
    dataset = ReviewDataset(encodings, labels.tolist())
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    return {"train": loader, "validation": loader, "test": loader}


# ------------------------------------------------------------------ model

def test_mean_pooling_ignores_padding():
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.equal(mean_pooling(hidden, mask), torch.tensor([[2.0, 2.0]]))


def test_pooling_choice_adds_no_weights(tiny_bert_dir):
    # Same weight names for both strategies, and the names the saved
    # best_model.pt uses: bert.*, classifier.weight, classifier.bias.
    cls_keys = set(BERTClassifier(tiny_bert_dir, pooling="cls").state_dict())
    mean_keys = set(BERTClassifier(tiny_bert_dir, pooling="mean").state_dict())
    assert cls_keys == mean_keys
    assert {"classifier.weight", "classifier.bias"} <= cls_keys
    assert all(k.startswith(("bert.", "classifier.")) for k in cls_keys)


def test_unknown_pooling_is_rejected(tiny_bert_dir):
    with pytest.raises(ValueError, match="pooling"):
        BERTClassifier(tiny_bert_dir, pooling="attention")


# ------------------------------------------------------------ optimisation

def test_layer_wise_learning_rates():
    rate = lambda name: layer_learning_rate(name, base_lr=1.0, decay=0.5, num_layers=12)
    assert rate("classifier.weight") == 1.0
    assert rate("bert.pooler.dense.weight") == 1.0
    assert rate("bert.encoder.layer.11.output.dense.weight") == 1.0
    assert rate("bert.encoder.layer.10.output.dense.weight") == 0.5
    assert rate("bert.encoder.layer.0.attention.self.query.weight") == 0.5 ** 11
    assert rate("bert.embeddings.word_embeddings.weight") == 0.5 ** 12


def test_no_weight_decay_on_bias_and_layernorm(tiny_bert_dir):
    model = build_model(tiny_config(tiny_bert_dir))
    optimizer = build_optimizer(model, tiny_config(tiny_bert_dir))
    decay_of = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    for name, parameter in model.named_parameters():
        expected = 0.0 if name.endswith(("bias", "LayerNorm.weight")) else 0.01
        assert decay_of[id(parameter)] == expected, name
    assert len(decay_of) == len(list(model.parameters()))  # every weight is trained


def test_schedule_warms_up_then_decays_to_zero():
    weight = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([weight], lr=1.0)
    scheduler = build_scheduler(optimizer, BertConfig(epochs=4, warmup_proportion=0.1), steps_per_epoch=25)
    rates = []
    for _ in range(100):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == 0.0                      # starts at zero
    assert rates[10] == pytest.approx(1.0)      # peak after 10% of 100 steps
    assert rates[:11] == sorted(rates[:11])     # rises during warm-up
    assert rates[10:] == sorted(rates[10:], reverse=True)  # then only falls
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)


# ---------------------------------------------------------------- training

def test_fit_trains_and_keeps_best_checkpoint(tiny_bert_dir, tmp_path):
    config = tiny_config(tiny_bert_dir)
    torch.manual_seed(0)
    model = build_model(config)
    result = fit(model, fake_loaders(), config, torch.device("cpu"), tmp_path)

    assert [row["epoch"] for row in result.history] == [1, 2]
    assert 1 <= result.best_epoch <= 2
    assert result.best_val_f1 == max(row["val_f1"] for row in result.history)
    for name in ("best_model.pt", "training_history.csv", "training_summary.json"):
        assert (tmp_path / name).exists()

    reloaded = build_model(config)
    load_weights(reloaded, result.checkpoint_path, torch.device("cpu"))
    assert not reloaded.training


def test_missing_checkpoint_gives_clear_error(tiny_bert_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="Google Drive"):
        load_weights(build_model(tiny_config(tiny_bert_dir)), tmp_path / "none.pt", "cpu")


# ------------------------------------------------------------------ config

def test_config_command_line_overrides():
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    config = config_from_args(parser.parse_args(["--seed", "7", "--pooling", "mean",
                                                 "--learning-rate", "3e-5"]))
    assert (config.seed, config.pooling, config.learning_rate) == (7, "mean", 3e-5)
    assert config.batch_size == BertConfig().batch_size  # untouched fields keep defaults


def test_defaults_are_the_paper_settings():
    config = BertConfig()
    assert config.model_name == "bert-base-uncased"
    assert (config.batch_size, config.epochs, config.learning_rate) == (24, 4, 2e-5)
    assert (config.dropout, config.layer_decay, config.warmup_proportion) == (0.1, 0.95, 0.1)
    assert config.pooling == "cls"


# ------------------------------------------------------------ seed runner

def test_seed_runner_chooses_on_validation_and_tests_only_two_variants(tmp_path, monkeypatch):
    from bert_fine_tune import run_seeds
    from bert_fine_tune.training import TrainingResult

    scored = []  # (variant pooling, split) of every scoring call

    def fake_training(config, run_dir):
        run_dir.mkdir(parents=True)
        return TrainingResult(best_epoch=2, checkpoint_path=run_dir / "best_model.pt")

    def fake_scores(config, checkpoint, split):
        scored.append((config.pooling, split))
        # Max pooling is best on validation; each seed shifts the score a little.
        bonus = {"cls": 0.0, "mean": 0.05, "max": 0.1}[config.pooling]
        accuracy = 0.8 + 0.01 * config.seed + bonus
        return {"accuracy": accuracy, "macro_f1": accuracy, "error_rate": 1 - accuracy}, [], []

    monkeypatch.setattr(run_seeds, "run_training", fake_training)
    monkeypatch.setattr(run_seeds, "evaluate_checkpoint", fake_scores)
    run_seeds.main(["--seeds", "1", "2", "--work-dir", str(tmp_path / "work"),
                    "--results-dir", str(tmp_path / "results")])

    # Validation for all 3 variants x 2 seeds; test only for original + chosen (max).
    assert sorted(set(p for p, split in scored if split == "validation")) == ["cls", "max", "mean"]
    assert sorted(p for p, split in scored if split == "test") == ["cls", "cls", "max", "max"]
    # Every validation score was computed before the first test score.
    first_test = [split for _, split in scored].index("test")
    assert all(split == "validation" for _, split in scored[:first_test])
    assert first_test == 6

    summary = pd.read_csv(tmp_path / "results" / "summary.csv", header=[0, 1], index_col=0)
    assert summary.loc["original", ("test_accuracy", "mean")] == pytest.approx(0.815)
    assert summary.loc["max_pooling", ("test_accuracy", "mean")] == pytest.approx(0.915)
    assert pd.isna(summary.loc["mean_pooling", ("test_accuracy", "mean")])  # never tested
    assert not (tmp_path / "work").exists()  # checkpoints cleaned up


def test_ensemble_averages_probabilities():
    import numpy as np

    from bert_fine_tune.ensemble import ensemble_predictions

    # Member 1 is unsure and wrong on review 0; members 2 and 3 are confident and right.
    members = [np.array([[0.45, 0.55], [0.9, 0.1]]),
               np.array([[0.8, 0.2], [0.6, 0.4]]),
               np.array([[0.7, 0.3], [0.2, 0.8]])]
    np.testing.assert_array_equal(ensemble_predictions(members), [0, 0])


def run_fake_ensemble(tmp_path, monkeypatch, ensemble_bonus):
    """Run run_ensemble.main with training and prediction replaced by fakes."""
    import numpy as np

    from bert_fine_tune import run_ensemble

    calls = []
    labels = np.array([0, 1] * 50)

    def fake_member_probabilities(seed, work_dir, split):
        calls.append((seed, split))
        rng = np.random.default_rng(seed)
        correct = rng.random(len(labels)) < 0.8 + ensemble_bonus * (seed % 10) / 10
        predicted = np.where(correct, labels, 1 - labels)
        probs = np.column_stack([1 - predicted, predicted]) * 0.6 + 0.2
        return labels, probs

    monkeypatch.setattr(run_ensemble, "train_member", lambda seed, work_dir: work_dir.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(run_ensemble, "member_probabilities", fake_member_probabilities)
    results = tmp_path / "results"
    results.mkdir()
    pd.DataFrame({("val_macro_f1", "mean"): [0.85], ("val_macro_f1", "std"): [0.01]},
                 index=pd.Index(["original"], name="variant")).to_csv(results / "summary.csv")
    run_ensemble.main(["--work-dir", str(tmp_path / "work"), "--results-dir", str(results)])
    return calls, results


def test_ensemble_runner_scores_test_only_after_the_gate(tmp_path, monkeypatch):
    calls, results = run_fake_ensemble(tmp_path, monkeypatch, ensemble_bonus=0.15)
    splits = [split for _, split in calls]
    first_test = splits.index("test")
    assert first_test == 9 and set(splits[:first_test]) == {"validation"}   # 9 members validated first
    runs = pd.read_csv(results / "round2_runs.csv")
    assert list(runs["ensemble"]) == ["A", "B", "C"] and "test_accuracy" in runs
    assert not (tmp_path / "work").exists()


def test_ensemble_runner_never_touches_test_when_gate_fails(tmp_path, monkeypatch):
    calls, results = run_fake_ensemble(tmp_path, monkeypatch, ensemble_bonus=-0.5)
    assert all(split == "validation" for _, split in calls)
    runs = pd.read_csv(results / "round2_runs.csv")
    assert "test_accuracy" not in runs
    summary = pd.read_csv(results / "round2_summary.csv", index_col=0)
    assert summary.loc["gate_passed", "mean"] == 0.0


def test_max_pooling_ignores_padding():
    from bert_fine_tune.model import max_pooling

    hidden = torch.tensor([[[1.0, 5.0], [3.0, 2.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.equal(max_pooling(hidden, mask), torch.tensor([[3.0, 5.0]]))


# --------------------------------------------------------------- predictor

def test_predictor_cleans_text_and_returns_a_label(tiny_bert_dir, tmp_path):
    pytest.importorskip("transformers")
    from bert_fine_tune.checkpoints import save_weights
    from bert_fine_tune.predict import SentimentPredictor

    config = tiny_config(tiny_bert_dir)
    checkpoint = tmp_path / "model.pt"
    save_weights(build_model(config), checkpoint)

    predictor = SentimentPredictor.from_checkpoint(checkpoint, config)
    prediction = predictor.predict("It&#8217;s  a  great film !")
    assert prediction.label in ("negative", "positive")
    assert 0.5 <= prediction.confidence <= 1.0
    with pytest.raises(ValueError, match="empty"):
        predictor.predict("   ")
