"""
Unit tests for app/model.py.

Split deliberately into two groups:
  - Fast tests that don't touch the actual model weights (preprocessing,
    input validation) — these always run, even without models/ downloaded.
  - Integration tests that load real models and check real predictions —
    these are skipped automatically if models/ isn't present, since a
    fresh clone of this repo won't have the ~1.3GB of weights until you've
    run train_models.ipynb and dropped them in.
"""

import os

import pytest

from app.model import MODEL_CONFIG, predict, preprocess_tweet

MODELS_AVAILABLE = all(
    os.path.isdir(cfg["dir"]) for cfg in MODEL_CONFIG.values()
)
skip_if_no_models = pytest.mark.skipif(
    not MODELS_AVAILABLE,
    reason="models/ directory not found — run train_models.ipynb and drop the checkpoints in first",
)


# ---------------------------------------------------------------------------
# Preprocessing — pure logic, no model needed
# ---------------------------------------------------------------------------

def test_preprocess_removes_url():
    result = preprocess_tweet("check this out http://example.com/thing", url_token="HTTPURL")
    assert "http://example.com" not in result
    assert "HTTPURL" in result


def test_preprocess_removes_url_no_token():
    """RoBERTa/DistilBERT configs use url_token='' — URL should just disappear."""
    result = preprocess_tweet("check this out http://example.com/thing", url_token="")
    assert "http://example.com" not in result
    assert "HTTPURL" not in result


def test_preprocess_normalises_mentions():
    result = preprocess_tweet("hey @someuser how's it going")
    assert "@someuser" not in result
    assert "@USER" in result


def test_preprocess_strips_hashtag_symbol_keeps_word():
    result = preprocess_tweet("loving this #sunshine today")
    assert "#sunshine" not in result
    assert "sunshine" in result


def test_preprocess_converts_emoji():
    result = preprocess_tweet("great news 🎉")
    assert "🎉" not in result
    # preprocess_tweet uses space delimiters (not colons), so 🎉 becomes "party_popper"
    assert "party_popper" in result


def test_preprocess_collapses_whitespace():
    result = preprocess_tweet("too    many     spaces")
    assert "  " not in result


def test_preprocess_handles_plain_text_unchanged():
    result = preprocess_tweet("This is a perfectly normal sentence")
    assert result == "This is a perfectly normal sentence"


# ---------------------------------------------------------------------------
# predict() input validation — fails before any model loading happens
# ---------------------------------------------------------------------------

def test_predict_empty_string_raises():
    with pytest.raises(ValueError):
        predict("", model="bertweet")


def test_predict_whitespace_only_raises():
    with pytest.raises(ValueError):
        predict("   ", model="bertweet")


def test_predict_unknown_model_raises():
    with pytest.raises(ValueError):
        predict("some text", model="not-a-real-model")


# ---------------------------------------------------------------------------
# Integration tests — require real model weights on disk
# ---------------------------------------------------------------------------

@skip_if_no_models
def test_predict_bertweet_clearly_positive():
    result = predict("This is genuinely the best thing that has happened all week", model="bertweet")
    assert result["label"] == "positive"
    assert result["confidence"] > 0.5


@skip_if_no_models
def test_predict_clearly_negative():
    result = predict("This is the worst day of my life, everything is going wrong", model="bertweet")
    assert result["label"] == "negative"
    assert result["confidence"] > 0.5


@skip_if_no_models
def test_predict_probabilities_sum_to_one():
    result = predict("The meeting is scheduled for 3pm on Thursday", model="roberta")
    total = sum(result["probabilities"].values())
    assert abs(total - 1.0) < 0.01


@skip_if_no_models
def test_predict_all_returns_three_results():
    result = predict("Mixed feelings about this one", model="all")
    assert "results" in result
    assert len(result["results"]) == 3
    names = {r["model"] for r in result["results"]}
    assert names == {"bertweet", "roberta", "distilbert"}
