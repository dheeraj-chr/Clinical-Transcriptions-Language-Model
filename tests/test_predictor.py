"""MedicalSpecialtyPredictor on toy BiLSTM checkpoints (no trained model files needed)."""

import json

import pytest
import torch

from app.predictor import (
    FALLBACK_CLASS_NAMES,
    MANIFEST_FILE,
    MODEL_REGISTRY,
    MedicalSpecialtyPredictor,
)
from tests.conftest import TOY_BILSTMS, write_toy_bilstm

BILSTM_IDS = [mid for mid, spec in MODEL_REGISTRY.items() if spec["kind"] == "bilstm"]
NOTE = "The patient reports chest pain radiating to the left arm and a history of heart disease."


@pytest.fixture(scope="module")
def toy_predictors(toy_model_dir):
    return {mid: MedicalSpecialtyPredictor(mid, model_dir=toy_model_dir) for mid in BILSTM_IDS}


def test_truncation_is_read_from_checkpoint(toy_predictors):
    for model_id, pred in toy_predictors.items():
        _, _, truncation, max_len = TOY_BILSTMS[MODEL_REGISTRY[model_id]["family"]]
        assert (pred.truncation, pred.max_seq_len) == (truncation, max_len)


def test_architecture_is_read_from_checkpoint(toy_predictors):
    assert type(toy_predictors["baseline_bilstm"].model).__name__ == "BiLSTMClassifier"
    assert type(toy_predictors["attention_bilstm"].model).__name__ == "AttentionBiLSTM"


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
        toy_predictors["baseline_bilstm"].predict(text)


def test_attention_model_ignores_padding(toy_predictors):
    model = toy_predictors["attention_bilstm"].model
    device = next(model.parameters()).device
    short = torch.tensor([[1, 2, 3, 4, 5]], device=device)
    padded = torch.cat([short, torch.zeros(1, 20, dtype=torch.long, device=device)], dim=1)
    with torch.no_grad():
        assert torch.allclose(model(short), model(padded), atol=1e-5)


def test_unknown_model_id_is_rejected(toy_model_dir):
    with pytest.raises(ValueError):
        MedicalSpecialtyPredictor("no_such_model", model_dir=toy_model_dir)


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        MedicalSpecialtyPredictor("baseline_bilstm", model_dir=str(tmp_path))


def test_transformer_without_manifest_entry_raises(toy_model_dir):
    # The toy manifest lists only the BiLSTMs, so the BERT folder name is unknown.
    with pytest.raises(FileNotFoundError):
        MedicalSpecialtyPredictor("bio_clinicalbert", model_dir=toy_model_dir)


def test_manifest_path_overrides_default(tmp_path):
    write_toy_bilstm(tmp_path / "renamed.pt", "baseline", "head_tail", 16)
    (tmp_path / MANIFEST_FILE).write_text(
        json.dumps({"Baseline BiLSTM": {"path": "renamed.pt", "kind": "bilstm"}})
    )
    pred = MedicalSpecialtyPredictor("baseline_bilstm", model_dir=str(tmp_path))
    assert pred.path.endswith("renamed.pt")
    assert (pred.truncation, pred.max_seq_len) == ("head_tail", 16)


def test_bilstm_without_manifest_uses_default_path(tmp_path):
    write_toy_bilstm(tmp_path / "attention_bilstm.pt", "attention", "head", 16)
    pred = MedicalSpecialtyPredictor("attention_bilstm", model_dir=str(tmp_path))
    assert (pred.truncation, pred.max_seq_len) == ("head", 16)
