"""FastAPI endpoints, served with the toy BiLSTMs (the transformers are absent and fail to load)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.predictor import FALLBACK_CLASS_NAMES
from tests.conftest import TOY_BILSTM_IDS, TRANSFORMER_IDS

NOTE = "Chest pain radiating to the left arm with shortness of breath."


@pytest.fixture
def client(use_toy_models):
    with TestClient(app) as test_client:   # runs the startup model loading
        yield test_client


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert set(response.json()["available_models"]) == set(TOY_BILSTM_IDS)


def test_health_reports_loaded_and_failed_models(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert set(body["loaded_models"]) == set(TOY_BILSTM_IDS)
    assert set(body["failed_models"]) == set(TRANSFORMER_IDS)


def test_models_lists_loaded_models_with_metadata(client):
    models = client.get("/models").json()["models"]
    assert {m["id"] for m in models} == set(TOY_BILSTM_IDS)
    for m in models:
        assert {"label", "family", "family_label", "best_in_family", "truncation", "max_seq_len",
                "val_macro_f1", "test_accuracy", "test_macro_f1"} <= set(m)
        assert m["truncation"] in {"head", "head_tail"}


def test_models_marks_one_best_model_per_loaded_family(client):
    models = client.get("/models").json()["models"]
    best = {m["family"]: m["id"] for m in models if m["best_in_family"]}
    assert best == {
        "attention_bilstm": "attention_bilstm_head_512",
        "baseline_bilstm": "baseline_bilstm_head_tail_256",
    }


def test_predict_returns_prediction(client):
    response = client.post("/predict", json={"transcription": NOTE, "model": "attention_bilstm_head_256"})
    assert response.status_code == 200

    body = response.json()
    assert body["model"] == "attention_bilstm_head_256"
    assert body["predicted_specialty"] in FALLBACK_CLASS_NAMES
    assert len(body["top_predictions"]) == 3


def test_predict_family_id_uses_the_best_variant(client):
    response = client.post("/predict", json={"transcription": NOTE, "model": "Baseline_BiLSTM"})
    assert response.status_code == 200
    assert response.json()["model"] == "baseline_bilstm_head_tail_256"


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
