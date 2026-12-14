"""Checks on the trained models in models/. Skipped when they are not downloaded."""

import pytest

from app.predictor import (
    BERT_MAX_LEN,
    FALLBACK_CLASS_NAMES,
    MODEL_REGISTRY,
    MedicalSpecialtyPredictor,
    encode_for_bert,
)
from app.sample_notes import IN_SCOPE


@pytest.fixture(scope="module")
def real_predictors(real_model_dir):
    return {mid: MedicalSpecialtyPredictor(mid, model_dir=real_model_dir) for mid in MODEL_REGISTRY}


def test_every_model_loads_with_the_13_classes(real_predictors):
    for model_id, pred in real_predictors.items():
        assert sorted(pred.labels) == sorted(FALLBACK_CLASS_NAMES), model_id
        assert pred.truncation in {"head", "head_tail"}


def test_probabilities_sum_to_one(real_predictors):
    for pred in real_predictors.values():
        probs = pred.probabilities(IN_SCOPE[0]["text"])
        assert probs.shape == (13,)
        assert abs(probs.sum().item() - 1.0) < 1e-4


def test_long_note_fits_bert_input(real_predictors):
    long_note = " ".join(s["text"] for s in IN_SCOPE) * 3
    for pred in real_predictors.values():
        if pred.kind != "transformer":
            continue
        encoded = encode_for_bert(long_note, pred.tokenizer, pred.truncation)
        ids = encoded["input_ids"]
        assert len(ids) == BERT_MAX_LEN
        assert ids[0] == pred.tokenizer.cls_token_id
        assert ids[-1] == pred.tokenizer.sep_token_id
