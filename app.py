"""Streamlit demo: type a movie review, get the fine-tuned BERT's sentiment.

    streamlit run app.py

Needs submission/bert_fine_tune/best_model.pt (see README).
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "submission"))

from bert_fine_tune.predict import Prediction, SentimentPredictor  # noqa: E402
from project_paths import BERT_CHECKPOINT  # noqa: E402


@st.cache_resource  # load the 418 MB model once, not on every click
def load_predictor() -> SentimentPredictor:
    return SentimentPredictor.from_checkpoint(BERT_CHECKPOINT)


def show_header() -> None:
    st.set_page_config(page_title="BERT Sentiment Analysis", page_icon="🎬", layout="centered")
    st.title("🎬 Movie Review Sentiment Analysis")
    st.write("Enter a movie review and our fine-tuned BERT model will predict "
             "whether its sentiment is positive or negative.")
    st.divider()


def show_prediction(prediction: Prediction) -> None:
    st.subheader("Prediction")
    if prediction.label == "positive":
        st.success("😊 Positive review")
    else:
        st.error("😞 Negative review")
    st.metric("Model confidence", f"{prediction.confidence:.2%}")


def main() -> None:
    show_header()

    if not BERT_CHECKPOINT.exists():
        st.error(f"Checkpoint not found: {BERT_CHECKPOINT}. Download best_model.pt first (see README).")
        st.stop()

    with st.spinner("Loading BERT..."):
        predictor = load_predictor()
    st.caption(f"Model loaded | device: {predictor.device}")

    review = st.text_area("Your movie review:", height=150,
                          placeholder="Example: a gripping, beautifully acted drama.")
    if st.button("Analyze sentiment", type="primary"):
        if not review.strip():
            st.warning("Please enter a review first.")
        else:
            show_prediction(predictor.predict(review))

    st.divider()
    st.caption("bert-base-uncased fine-tuned on Rotten Tomatoes movie review snippets")


main()
