import streamlit as st
import numpy as np
import joblib
import torch
import tensorflow as tf
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Configuration from final model
# -----------------------------
BERT_WEIGHT = 0.9
BIGRU_WEIGHT = 0.1
OOS_THRESHOLD = 0.4
MAX_LEN = 32
NUM_CLASSES = 151

BERT_DIR = "Alokamit310/intent-classifier-bert"
RNN_MODEL_PATH = "models/bi_gru_bi_gru-2.h5"
RNN_TOKENIZER_PATH = "models/keras_tokenizer.pkl"
LABEL_ENCODER_PATH = "models/label_encoder.pkl"

st.set_page_config(
    page_title="Intent Classifier",
    page_icon="🤖",
    layout="centered"
)

@st.cache_resource
def load_models():
    # BERT tokenizer was originally trained with:
    # AutoTokenizer.from_pretrained("bert-base-uncased")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    bert_model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    bert_model = bert_model.to("cpu")
    bert_model.eval()

    bigru_model = tf.keras.models.load_model(RNN_MODEL_PATH, compile=False)
    bigru_model.trainable = False

    keras_tokenizer = joblib.load(RNN_TOKENIZER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    return tokenizer, bert_model, bigru_model, keras_tokenizer, label_encoder


def predict(text, tokenizer, bert_model, bigru_model, keras_tokenizer, label_encoder):
    # ---------- BERT ----------
    bert_inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=32,
        padding=True
    )

    with torch.no_grad():
        bert_output = bert_model(**bert_inputs)
        bert_probs = torch.softmax(bert_output.logits, dim=-1).cpu().numpy()[0]

    # ---------- Bi-GRU ----------
    seq = keras_tokenizer.texts_to_sequences([text])
    seq = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    bigru_probs = bigru_model.predict(seq, verbose=0)[0]

    # ---------- Ensemble ----------
    ensemble_probs = (
        BERT_WEIGHT * bert_probs +
        BIGRU_WEIGHT * bigru_probs
    )

    predicted_idx = int(np.argmax(ensemble_probs))
    confidence = float(np.max(ensemble_probs))

    # Same OOS threshold logic used in the notebook
    oos_idx = int(list(label_encoder.classes_).index("oos"))

    if confidence < OOS_THRESHOLD:
        predicted_idx = oos_idx

    predicted_label = str(label_encoder.inverse_transform([predicted_idx])[0])

    return predicted_label, confidence, bert_probs, bigru_probs, ensemble_probs


# -----------------------------
# UI
# -----------------------------
st.title("🤖 Intent Classification")
st.caption("BERT + Bi-GRU Confidence-Aware Ensemble")

with st.expander("Model configuration"):
    st.write("BERT weight:", BERT_WEIGHT)
    st.write("Bi-GRU weight:", BIGRU_WEIGHT)
    st.write("OOS threshold:", OOS_THRESHOLD)
    st.write("Number of intents:", NUM_CLASSES)

text = st.text_area(
    "Enter your query",
    placeholder="Example: I want to check my account balance",
    height=120
)

if st.button("Predict Intent", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Please enter a query.")
    else:
        try:
            with st.spinner("Loading models and predicting..."):
                tokenizer, bert_model, bigru_model, keras_tokenizer, label_encoder = load_models()
                label, confidence, bert_probs, bigru_probs, ensemble_probs = predict(
                    text.strip(),
                    tokenizer,
                    bert_model,
                    bigru_model,
                    keras_tokenizer,
                    label_encoder
                )

            st.success(f"Predicted Intent: **{label}**")
            st.metric("Ensemble Confidence", f"{confidence:.2%}")

            if confidence < OOS_THRESHOLD:
                st.info(
                    f"Confidence is below the OOS threshold ({OOS_THRESHOLD:.2f}), "
                    "so the query was routed to **oos**."
                )

            with st.expander("Prediction details"):
                bert_idx = int(np.argmax(bert_probs))
                bigru_idx = int(np.argmax(bigru_probs))
                ens_idx = int(np.argmax(ensemble_probs))

                st.write(
                    "BERT top class:",
                    str(label_encoder.inverse_transform([bert_idx])[0]),
                    f"({bert_probs[bert_idx]:.2%})"
                )
                st.write(
                    "Bi-GRU top class:",
                    str(label_encoder.inverse_transform([bigru_idx])[0]),
                    f"({bigru_probs[bigru_idx]:.2%})"
                )
                st.write(
                    "Ensemble top class:",
                    str(label_encoder.inverse_transform([ens_idx])[0]),
                    f"({ensemble_probs[ens_idx]:.2%})"
                )

        except Exception as e:
            st.error("Model loading/inference failed.")
            st.exception(e)
            st.markdown(
                "If the error mentions missing BERT tokenizer files, the app will "
                "use the original `bert-base-uncased` tokenizer from Hugging Face; "
                "make sure the deployment has internet access during first startup."
            )





