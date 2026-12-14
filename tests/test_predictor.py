"""MedicalSpecialtyPredictor on toy BiLSTM checkpoints (no trained model files needed)."""

import pytest
import torch

from app.predictor import (
    FALLBACK_CLASS_NAMES,
    MODEL_REGISTRY,
    MedicalSpecialtyPredictor,
)
from tests.conftest import TOY_BILSTM_IDS, write_toy_bilstm

NOTE = "The patient reports chest pain radiating to the left arm and a history of heart disease."


@pytest.fixture(scope="module")
def toy_predictors(toy_model_dir):
    return {mid: MedicalSpecialtyPredictor(mid, model_dir=toy_model_dir) for mid in TOY_BILSTM_IDS}


def test_every_bilstm_variant_loads(toy_predictors):
    assert set(toy_predictors) == set(TOY_BILSTM_IDS)
    assert len(toy_predictors) == 8


def test_truncation_matches_registry(toy_predictors):
    for model_id, pred in toy_predictors.items():
        spec = MODEL_REGISTRY[model_id]
        assert (pred.truncation, pred.max_seq_len) == (spec["truncation"], spec["max_seq_len"])


def test_architecture_matches_family(toy_predictors):
    for model_id, pred in toy_predictors.items():
        expected = "AttentionBiLSTM" if pred.family == "attention_bilstm" else "BiLSTMClassifier"
        assert type(pred.model).__name__ == expected, model_id


def test_thirteen_labels(toy_predictors):
    for pred in toy_predictors.values():
        assert len(pred.labels) == 13
        assert pred.labels == FALLBACK_CLASS_NAMES


def test_prediction_output_format(toy_predictors):
    for pred in toy_predictors.values():
        result = pred.predict(NOTE)

        assert set(result) == {"predicted_specialty", "confidence", "top_predictions"}
        assert result["predicted_specialty"] in FALLBACK_CLASS_NAMES
        assert 0.0 <= result["confidence"] <= 1.0

        top = result["top_predictions"]
        assert len(top) == 3
        assert all(set(item) == {"specialty", "confidence"} for item in top)
        assert top[0]["specialty"] == result["predicted_specialty"]
        assert top[0]["confidence"] == result["confidence"]
        confidences = [item["confidence"] for item in top]
        assert confidences == sorted(confidences, reverse=True)


def test_probabilities_sum_to_one(toy_predictors):
    for pred in toy_predictors.values():
        probs = pred.probabilities(NOTE)
        assert probs.shape == (13,)
        assert torch.all(probs >= 0)
        assert abs(probs.sum().item() - 1.0) < 1e-5


def test_prediction_is_deterministic(toy_predictors):
    for pred in toy_predictors.values():
        assert pred.predict(NOTE) == pred.predict(NOTE)


def test_text_without_known_words_still_predicts(toy_predictors):
    for pred in toy_predictors.values():
        result = pred.predict("zzqx qqzx xxqz")
        assert result["predicted_specialty"] in FALLBACK_CLASS_NAMES


@pytest.mark.parametrize("text", ["", "   \n\t", None, 42])
def test_blank_or_non_string_input_is_rejected(toy_predictors, text):
    with pytest.raises(ValueError):
        toy_predictors["baseline_bilstm_head_256"].predict(text)


def test_attention_model_ignores_padding(toy_predictors):
    model = toy_predictors["attention_bilstm_head_512"].model
    device = next(model.parameters()).device
    short = torch.tensor([[1, 2, 3, 4, 5]], device=device)
    padded = torch.cat([short, torch.zeros(1, 20, dtype=torch.long, device=device)], dim=1)
    with torch.no_grad():
        assert torch.allclose(model(short), model(padded), atol=1e-5)


def test_family_id_loads_the_best_variant(toy_model_dir):
    pred = MedicalSpecialtyPredictor("attention_bilstm", model_dir=toy_model_dir)
    assert pred.model_id == "attention_bilstm_head_512"
    assert MODEL_REGISTRY[pred.model_id]["best_in_family"]


def test_unknown_model_id_is_rejected(toy_model_dir):
    with pytest.raises(ValueError):
        MedicalSpecialtyPredictor("no_such_model", model_dir=toy_model_dir)


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        MedicalSpecialtyPredictor("baseline_bilstm_head_256", model_dir=str(tmp_path))


def test_missing_transformer_folder_raises(toy_model_dir):
    with pytest.raises(FileNotFoundError):
        MedicalSpecialtyPredictor("bio_clinicalbert_head", model_dir=toy_model_dir)


def test_checkpoint_with_other_truncation_is_rejected(tmp_path):
    # A head_tail-256 checkpoint saved under the head-256 file name must not load silently.
    spec = MODEL_REGISTRY["baseline_bilstm_head_256"]
    write_toy_bilstm(tmp_path / spec["path"], "baseline", "head_tail", 256)
    with pytest.raises(ValueError, match="registry expects"):
        MedicalSpecialtyPredictor("baseline_bilstm_head_256", model_dir=str(tmp_path))
