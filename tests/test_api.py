"""
Tests for the FastAPI endpoints in app/main.py.

Uses FastAPI's TestClient, which calls the app directly in-process —
no need for a running uvicorn server to run these tests.

Same split as test_model.py: validation-error tests always run (they
fail before the model ever loads), real-prediction tests are skipped
if models/ isn't present.
"""

import os

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import MODEL_CONFIG

client = TestClient(app)

MODELS_AVAILABLE = all(
    os.path.isdir(cfg["dir"]) for cfg in MODEL_CONFIG.values()
)
skip_if_no_models = pytest.mark.skipif(
    not MODELS_AVAILABLE,
    reason="models/ directory not found — run train_models.ipynb and drop the checkpoints in first",
)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200


def test_health_lists_all_three_models():
    response = client.get("/health")
    data = response.json()
    assert set(data["available_models"]) == {"bertweet", "roberta", "distilbert"}


# ---------------------------------------------------------------------------
# /predict — validation (no model loading required)
# ---------------------------------------------------------------------------

def test_predict_empty_text_returns_422():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_predict_missing_text_field_returns_422():
    response = client.post("/predict", json={"model": "bertweet"})
    assert response.status_code == 422


def test_predict_invalid_model_choice_returns_422():
    """model is a Literal type — an unlisted value should fail schema validation."""
    response = client.post("/predict", json={"text": "hello", "model": "gpt-5"})
    assert response.status_code == 422


def test_predict_text_too_long_returns_422():
    response = client.post("/predict", json={"text": "a" * 2000})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# /predict — real predictions (require model weights on disk)
# ---------------------------------------------------------------------------

@skip_if_no_models
def test_predict_default_model_is_bertweet():
    response = client.post("/predict", json={"text": "This is wonderful news"})
    assert response.status_code == 200
    assert response.json()["model"] == "bertweet"


@skip_if_no_models
def test_predict_valid_request_returns_expected_shape():
    response = client.post("/predict", json={"text": "This is wonderful news", "model": "roberta"})
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "confidence" in data
    assert "probabilities" in data
    assert data["label"] in {"negative", "neutral", "positive"}


@skip_if_no_models
def test_predict_all_models_returns_list_of_three():
    response = client.post("/predict", json={"text": "This is wonderful news", "model": "all"})
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 3
