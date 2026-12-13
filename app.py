"""Streamlit demo: type a movie review, get the fine-tuned BERT's sentiment.

    streamlit run app.py

Needs submission/bert_fine_tune/best_model.pt (see README).
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "submission"))

from bert_fine_tune.predict import Prediction, SentimentPredictor  # noqa: E402
from project_paths import BERT_CHECKPOINT, DATA_DIR  # noqa: E402

TEST_CSV = DATA_DIR / "test.csv"
UNSURE_BELOW = 0.70  # confidence under this means the model is close to guessing

# Ready-made reviews for the demo: (button label, review text).
EXAMPLES = {
    "Clearly positive": [
        ("Gripping drama", "a gripping, beautifully acted drama that stays with you long after the credits."),
        ("Best of the year", "sensitive, insightful and beautifully rendered film. one of the best of the year."),
        ("Pleasant surprise", "i didn't expect much, but it surprised me in every way."),
    ],
    "Clearly negative": [
        ("Predictable", "the plot is predictable and the jokes fall flat."),
        ("Wasted cast", "great actors wasted on a terrible script."),
        ("Tired retread", "a mostly tired retread of several other mob tales."),
    ],
    "Tricky": [
        ("Mixed", "could use a little more humanity, but it never lacks in eye-popping visuals."),
        ("Glorious failure", "if it is a failure, it is a glorious failure."),
        ("Rating only", "10/10"),
    ],
}


@st.cache_resource  # load the 418 MB model once, not on every click
def load_predictor() -> SentimentPredictor:
    return SentimentPredictor.from_checkpoint(BERT_CHECKPOINT)


@st.cache_data
def load_test_reviews() -> pd.DataFrame:
    return pd.read_csv(TEST_CSV)


def use_review(text: str, true_label: str | None = None) -> None:
    """Button callback: put a review in the text box (runs before the page redraws)."""
    st.session_state.review = text
    st.session_state.true_label = true_label
    st.session_state.true_text = text if true_label else None
    st.session_state.analyze = True  # analyze right away, no second click needed


def pick_test_review() -> None:
    row = load_test_reviews().sample(1).iloc[0]
    use_review(row["text"], "positive" if row["label"] == 1 else "negative")


def show_header() -> None:
    st.set_page_config(page_title="BERT Sentiment Analysis", page_icon="🎬", layout="centered")
    st.title("🎬 Movie Review Sentiment Analysis")
    st.write("Type a movie review, or pick an example, and our fine-tuned BERT predicts "
             "whether it is positive or negative.")


def show_examples() -> None:
    st.subheader("Try an example")
    for group, examples in EXAMPLES.items():
        st.caption(group)
        for column, (label, text) in zip(st.columns(len(examples)), examples):
            column.button(label, on_click=use_review, args=(text,), width="stretch")
    st.button("🎲 Random review from our test set (the model never trained on it)",
              on_click=pick_test_review, width="stretch")


def show_prediction(prediction: Prediction, true_label: str | None) -> None:
    # Two classes, so the other probability is 1 - confidence.
    positive = prediction.confidence if prediction.label == "positive" else 1 - prediction.confidence

    st.subheader("Prediction")
    if prediction.label == "positive":
        st.success(f"😊 Positive review ({prediction.confidence:.0%} confident)")
    else:
        st.error(f"😞 Negative review ({prediction.confidence:.0%} confident)")

    left, right = st.columns(2)
    left.metric("Positive", f"{positive:.1%}")
    left.progress(positive)
    right.metric("Negative", f"{1 - positive:.1%}")
    right.progress(1 - positive)

    if prediction.confidence < UNSURE_BELOW:
        st.warning("The model is unsure (close to 50/50): the text is ambiguous or unlike "
                   "the reviews it was trained on.")
    if true_label:
        verdict = "✅ correct" if true_label == prediction.label else "❌ wrong"
        st.info(f"True label of this test review: **{true_label}**, so the model is {verdict}.")


def show_model_facts() -> None:
    with st.expander("What this model knows (and does not)"):
        st.markdown(
            "- Fine-tuned **bert-base-uncased** on **8,530 short critic snippets** from Rotten Tomatoes.\n"
            "- **88.93% accuracy** on 1,066 test reviews it never saw, so about 1 in 9 is wrong.\n"
            "- The training reviews contain **no star ratings** like \"10/10\", so the model cannot "
            "read them; it judges the words.\n"
            "- Labels come from the whole review's fresh / rotten mark, so phrases like \"not bad\" "
            "appear only in negative training reviews.\n"
            "- Sarcasm and mixed opinions are the hardest cases."
        )


def main() -> None:
    show_header()

    if not BERT_CHECKPOINT.exists():
        st.error(f"Checkpoint not found: {BERT_CHECKPOINT}. Download best_model.pt first (see README).")
        st.stop()

    with st.spinner("Loading BERT..."):
        predictor = load_predictor()

    show_examples()
    st.divider()

    review = st.text_area("Your movie review:", key="review", height=120,
                          placeholder="Example: a gripping, beautifully acted drama.")
    clicked = st.button("Analyze sentiment", type="primary")
    if clicked or st.session_state.pop("analyze", False):
        if not review.strip():
            st.warning("Please enter a review first.")
        else:
            # Only show the true label if the text is still the unchanged test review.
            is_test_review = review == st.session_state.get("true_text")
            true_label = st.session_state.get("true_label") if is_test_review else None
            show_prediction(predictor.predict(review), true_label)

    st.divider()
    show_model_facts()
    st.caption(f"bert-base-uncased fine-tuned on Rotten Tomatoes · device: {predictor.device}")


main()
