"""Synthetic sample notes used by demo.py."""

from app.predictor import FALLBACK_CLASS_NAMES
from app.sample_notes import IN_SCOPE, OUT_OF_SCOPE_LABELS, SAMPLES, strip_headers


def test_strip_headers_removes_all_caps_headers():
    text = "SUBJECTIVE: Chest pain. PREOPERATIVE DIAGNOSIS: Meniscus tear. PLAN: Rest."
    assert strip_headers(text) == "Chest pain. Meniscus tear. Rest."


def test_strip_headers_keeps_ordinary_text():
    text = "Patient reports chest pain: worse on exertion. ECG normal."
    assert strip_headers(text) == text


def test_sample_labels_are_valid():
    for sample in SAMPLES:
        assert sample["label"] in FALLBACK_CLASS_NAMES or sample["label"] in OUT_OF_SCOPE_LABELS


def test_out_of_scope_labels_are_not_trained_classes():
    assert not OUT_OF_SCOPE_LABELS & set(FALLBACK_CLASS_NAMES)


def test_in_scope_excludes_out_of_scope_samples():
    assert all(s["label"] in FALLBACK_CLASS_NAMES for s in IN_SCOPE)
    assert len(IN_SCOPE) == len(SAMPLES) - sum(s["label"] in OUT_OF_SCOPE_LABELS for s in SAMPLES)


def test_sample_ids_are_unique_and_texts_non_empty():
    assert len({s["id"] for s in SAMPLES}) == len(SAMPLES)
    assert all(s["text"].strip() for s in SAMPLES)
