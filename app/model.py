"""
Loads the fine-tuned BERTweet, RoBERTa, and DistilBERT checkpoints
(produced by train_models.ipynb) and exposes a predict() function that
can serve any of the three, or all of them for comparison.

Uses the same preprocessing per model as training — this matters: if
inference preprocessing drifts from training preprocessing, predictions
silently degrade. Keeping them in sync is a real production concern,
not busywork. Each model has its own url_token setting because BERTweet
was pretrained with an 'HTTPURL' vocabulary token and the others weren't
— see original notebook (NLP_part_B_CI7525_group8.ipynb) preprocessing cells.
"""

import re

import emoji
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 128
LABELS = {0: "negative", 1: "neutral", 2: "positive"}

# name -> (local model-weights dir, original HF checkpoint for tokenizer, url_token)
#
# NOTE on tokenizer loading: we always load the tokenizer from the ORIGINAL
# HuggingFace checkpoint, not from the local saved directory. This sidesteps
# a real bug we hit: BertweetTokenizer.save_pretrained() does not correctly
# persist its bpe.codes merge-rules file, so a tokenizer reloaded from a
# local save silently degrades to character-level splitting (e.g. "This"
# becomes ['T@@','h@@','i@@','s']) instead of real words — garbage input
# that made the fine-tuned model collapse to a single high-confidence label.
# The tokenizer's vocabulary doesn't change during fine-tuning, so loading
# it fresh from the original checkpoint every time is safe and robust.
MODEL_CONFIG = {
    "bertweet": {
        "dir": "models/bertweet-sentiment",
        "tokenizer_checkpoint": "cardiffnlp/bertweet-base-sentiment",
        "url_token": "HTTPURL",
    },
    "roberta": {
        "dir": "models/roberta-sentiment",
        "tokenizer_checkpoint": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "url_token": "",
    },
    "distilbert": {
        "dir": "models/distilbert-sentiment",
        "tokenizer_checkpoint": "distilbert-base-uncased",
        "url_token": "",
    },
}
DEFAULT_MODEL = "bertweet"  # best F1 macro (0.7016) in the original coursework evaluation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_loaded = {}  # name -> (tokenizer, model), lazy-loaded and cached


def _load(name: str):
    """Lazy-load a model + tokenizer once, cache it for subsequent requests."""
    if name not in MODEL_CONFIG:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODEL_CONFIG)} or 'all'")

    if name not in _loaded:
        cfg = MODEL_CONFIG[name]
        # Tokenizer: always from the original checkpoint (see note above)
        tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_checkpoint"])
        # Model weights: from your local fine-tuned save
        model = AutoModelForSequenceClassification.from_pretrained(cfg["dir"])
        model.to(device)
        model.eval()
        _loaded[name] = (tokenizer, model)

    return _loaded[name]


def preprocess_tweet(text: str, url_token: str = "HTTPURL") -> str:
    """Same cleaning logic used at training time — must stay identical."""
    replacement = url_token + " " if url_token else ""
    text = re.sub(r"http\S+|www\.\S+", replacement, text)
    text = re.sub(r"@\w+", "@USER", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _predict_one(text: str, name: str) -> dict:
    tokenizer, model = _load(name)
    url_token = MODEL_CONFIG[name]["url_token"]
    cleaned = preprocess_tweet(text, url_token=url_token)

    inputs = tokenizer(
        cleaned, max_length=MAX_LENGTH, padding="max_length",
        truncation=True, return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1).squeeze().cpu()

    predicted_idx = int(torch.argmax(probs).item())

    return {
        "model": name,
        "label": LABELS[predicted_idx],
        "confidence": round(float(probs[predicted_idx]), 4),
        "probabilities": {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))},
    }


def predict(text: str, model: str = DEFAULT_MODEL) -> dict:
    """
    Runs sentiment prediction on a single piece of text.

    Args:
        text: input text to classify
        model: one of "bertweet", "roberta", "distilbert", or "all"

    Returns:
        If a single model name: {"model", "label", "confidence", "probabilities"}
        If "all": {"results": [one dict per model, as above]}
    """
    if not text or not text.strip():
        raise ValueError("Input text must not be empty")

    if model == "all":
        return {"results": [_predict_one(text, name) for name in MODEL_CONFIG]}

    return _predict_one(text, model)

