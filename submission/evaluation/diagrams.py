"""Block diagrams of both models with layer sizes (report section 4).

From the ``submission`` folder:

    python -m evaluation.diagrams

Writes results/figures/bert_architecture.png and baseline_architecture.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from project_paths import FIGURES_DIR

# (label, output shape, colour) from input to output.
BERT_BLOCKS = [
    ("Review text", "\"a taut , intelligent drama .\"", "#E7E6E6"),
    ("WordPiece tokenizer (bert-base-uncased)", "[CLS] tokens [SEP] + padding  ->  (batch, 128)", "#DEEBF7"),
    ("Embeddings: token + position + segment", "(batch, 128, 768)", "#BDD7EE"),
    ("12 x Transformer encoder layer\n12 attention heads, hidden 768, feed-forward 3072", "(batch, 128, 768)", "#9DC3E6"),
    ("Pooling: [CLS] vector of the last layer", "(batch, 768)", "#FFE699"),
    ("Dropout  p = 0.1", "(batch, 768)", "#F8CBAD"),
    ("Linear  768 -> 2", "logits (batch, 2)", "#C5E0B4"),
    ("Softmax / CrossEntropyLoss", "negative | positive", "#E7E6E6"),
]

BASELINE_BLOCKS = [
    ("Review text", "", "#E7E6E6"),
    ("TF-IDF (fitted on train): unigrams + bigrams", "sparse (batch, 20000)", "#DEEBF7"),
    ("Linear  20000 -> 128", "(batch, 128)", "#9DC3E6"),
    ("ReLU", "(batch, 128)", "#FFE699"),
    ("Dropout  p = 0.3", "(batch, 128)", "#F8CBAD"),
    ("Linear  128 -> 2", "logits (batch, 2)", "#C5E0B4"),
    ("Softmax / CrossEntropyLoss", "negative | positive", "#E7E6E6"),
]


def draw_blocks(blocks, title: str, output_path: Path) -> None:
    box_height, gap = 0.62, 0.38
    height = len(blocks) * (box_height + gap)
    figure, axis = plt.subplots(figsize=(8, height * 0.95 + 0.6))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, height + 0.2)
    axis.axis("off")

    for index, (label, shape, colour) in enumerate(blocks):
        top = height - index * (box_height + gap)
        axis.add_patch(FancyBboxPatch((0.3, top - box_height), 6.0, box_height,
                                      boxstyle="round,pad=0.02,rounding_size=0.08",
                                      facecolor=colour, edgecolor="#404040", linewidth=1))
        axis.text(3.3, top - box_height / 2, label, ha="center", va="center", fontsize=10)
        axis.text(6.6, top - box_height / 2, shape, ha="left", va="center", fontsize=9, color="#404040")
        if index < len(blocks) - 1:
            axis.annotate("", xy=(3.3, top - box_height - gap + 0.02), xytext=(3.3, top - box_height - 0.02),
                          arrowprops={"arrowstyle": "->", "color": "#404040"})

    axis.set_title(title, fontsize=12, fontweight="bold")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def main():
    draw_blocks(BERT_BLOCKS, "BERT classifier (Sun et al., 2019)", FIGURES_DIR / "bert_architecture.png")
    draw_blocks(BASELINE_BLOCKS, "Baseline: TF-IDF + MLP", FIGURES_DIR / "baseline_architecture.png")
    print(f"Wrote diagrams to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
