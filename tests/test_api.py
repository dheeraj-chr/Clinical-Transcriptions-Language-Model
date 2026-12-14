"""FastAPI endpoints, served with the toy BiLSTMs (the transformers are absent and fail to load)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.predictor import FALLBACK_CLASS_NAMES

NOTE = "Chest pain radiating to the left arm with shortness of breath."


@pytest.fixture
def client(use_toy_models):
    with TestClient(app) as test_client:   # runs the startup model loading
        yield test_client


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert set(response.json()["available_models"]) == {"baseline_bilstm", "attention_bilstm"}


def test_health_reports_loaded_and_failed_models(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert set(body["loaded_models"]) == {"baseline_bilstm", "attention_bilstm"}
    assert set(body["failed_models"]) == {"bio_clinicalbert", "bert_base_cased"}


def test_models_lists_loaded_models_with_metadata(client):
    models = client.get("/models").json()["models"]
    assert {m["id"] for m in models} == {"baseline_bilstm", "attention_bilstm"}
    for m in models:
        assert {"label", "kind", "test_accuracy", "test_macro_f1", "truncation", "max_seq_len"} <= set(m)
        assert m["truncation"] in {"head", "head_tail"}


def test_predict_returns_prediction(client):
    response = client.post("/predict", json={"transcription": NOTE, "model": "attention_bilstm"})
    assert response.status_code == 200

    body = response.json()
    assert body["model"] == "attention_bilstm"
    assert body["predicted_specialty"] in FALLBACK_CLASS_NAMES
    assert len(body["top_predictions"]) == 3


def test_predict_model_id_is_case_insensitive(client):
    response = client.post("/predict", json={"transcription": NOTE, "model": "Baseline_BiLSTM"})
    assert response.status_code == 200
    assert response.json()["model"] == "baseline_bilstm"


def test_predict_empty_text_is_rejected(client):
    response = client.post("/predict", json={"transcription": "", "model": "baseline_bilstm"})
    assert response.status_code == 422


def test_predict_whitespace_text_is_rejected(client):
    response = client.post("/predict", json={"transcription": "   ", "model": "baseline_bilstm"})
    assert response.status_code == 400


def test_predict_missing_text_is_rejected(client):
    response = client.post("/predict", json={"model": "baseline_bilstm"})
    assert response.status_code == 422


def test_predict_unknown_model_is_rejected(client):
    response = client.post("/predict", json={"transcription": NOTE, "model": "gpt"})
    assert response.status_code == 400
    assert "Unsupported model" in response.json()["detail"]


def test_predict_model_that_failed_to_load_is_rejected(client):
    response = client.post("/predict", json={"transcription": NOTE, "model": "bio_clinicalbert"})
    assert response.status_code == 400
