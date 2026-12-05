
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = (
    Path(__file__).resolve().parent
    / "submission"
    / "bert_fine_tune"
    / "best_model.pt"
)


sys.path.insert(0, str(PROJECT_DIR))

from submission.bert_fine_tune.model import BERTClassifier


MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
DROPOUT = 0.1


st.set_page_config(
    page_title="BERT Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)


@st.cache_resource
def load_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = BERTClassifier(
        model_name=MODEL_NAME,
        num_classes=2,
        dropout=DROPOUT
    )

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, tokenizer, device


def predict_sentiment(text, model, tokenizer, device):
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    token_type_ids = encoding.get("token_type_ids")

    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)

    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        probabilities = F.softmax(logits, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()

    confidence = probabilities[0][prediction].item()

    label = "Positive" if prediction == 1 else "Negative"

    return label, confidence


st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review and our fine-tuned BERT model "
    "will predict whether its sentiment is Positive or Negative."
)

st.divider()

if not CHECKPOINT_PATH.exists():
    st.error(f"Checkpoint not found: {CHECKPOINT_PATH}")
    st.stop()

try:
    with st.spinner("Loading BERT model..."):
        model, tokenizer, device = load_model()

    st.caption(f"Model loaded successfully | Device: {device}")

except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()


review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was amazing and I really enjoyed it!",
    height=150
)

if st.button("Analyze Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")

    else:
        with st.spinner("Analyzing review..."):
            label, confidence = predict_sentiment(
                review,
                model,
                tokenizer,
                device
            )

        st.divider()
        st.subheader("Prediction Result")

        if label == "Positive":
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

st.divider()

st.caption(
    "Powered by BERT-Base-Uncased | Fine-tuned on Rotten Tomatoes"
)
