"""Consistency of MODEL_REGISTRY, the best-in-family marks and the class list."""

import pytest

from app.predictor import (
    BEST_MODEL_IDS,
    FALLBACK_CLASS_NAMES,
    FAMILIES,
    FAMILY_ALIASES,
    MODEL_REGISTRY,
    load_manifest,
    resolve_model_id,
)

REQUIRED_KEYS = {
    "label", "kind", "family", "config", "path", "truncation", "max_seq_len", "best_in_family",
    "val_macro_f1", "val_macro_f1_std", "test_accuracy", "test_accuracy_std",
    "test_macro_f1", "test_macro_f1_std", "enabled",
}


def test_registry_lists_all_twelve_variants():
    assert len(MODEL_REGISTRY) == 12
    per_family = {family: 0 for family in FAMILIES}
    for spec in MODEL_REGISTRY.values():
        per_family[spec["family"]] += 1
    assert per_family == {
        "bio_clinicalbert": 2, "bert_base_cased": 2, "attention_bilstm": 4, "baseline_bilstm": 4,
    }


def test_registry_entries_are_complete():
    for model_id, spec in MODEL_REGISTRY.items():
        assert REQUIRED_KEYS <= set(spec), f"{model_id} is missing keys"
        assert spec["kind"] == FAMILIES[spec["family"]]["kind"]
        assert spec["truncation"] in {"head", "head_tail"}
        assert isinstance(spec["enabled"], bool)


def test_paths_follow_the_notebook_naming():
    for spec in MODEL_REGISTRY.values():
        if spec["kind"] == "bilstm":
            assert spec["path"] == f"bilstm_{spec['config'].lower()}.pt"
        else:
            assert spec["path"] == spec["config"].lower()
            assert spec["max_seq_len"] == 512


def test_ids_labels_and_paths_are_unique():
    for key in ("label", "path", "config"):
        values = [spec[key] for spec in MODEL_REGISTRY.values()]
        assert len(set(values)) == len(values), key


def test_exactly_one_best_model_per_family():
    for family in FAMILIES:
        best = [mid for mid, spec in MODEL_REGISTRY.items()
                if spec["family"] == family and spec["best_in_family"]]
        assert len(best) == 1, family
    assert BEST_MODEL_IDS == [FAMILY_ALIASES[family] for family in FAMILIES]


def test_best_model_has_the_highest_validation_f1():
    # The notebook's selection rule: highest mean validation macro-F1 within the family.
    for family in FAMILIES:
        variants = {mid: spec for mid, spec in MODEL_REGISTRY.items() if spec["family"] == family}
        best = max(variants, key=lambda mid: variants[mid]["val_macro_f1"])
        assert variants[best]["best_in_family"], family


def test_metrics_are_valid():
    for model_id, spec in MODEL_REGISTRY.items():
        for key in ("val_macro_f1", "test_accuracy", "test_macro_f1"):
            assert 0.0 <= spec[key] <= 1.0, f"{model_id}.{key}"
            assert spec[f"{key}_std"] >= 0.0, f"{model_id}.{key}_std"


def test_family_ids_resolve_to_the_best_model():
    for family, model_id in FAMILY_ALIASES.items():
        assert resolve_model_id(family) == model_id
        assert resolve_model_id(family.upper()) == model_id
    assert resolve_model_id("attention_bilstm_head_256") == "attention_bilstm_head_256"
    assert resolve_model_id("gpt") is None


def test_thirteen_unique_class_names():
    assert len(FALLBACK_CLASS_NAMES) == 13
    assert len(set(FALLBACK_CLASS_NAMES)) == 13


def test_best_models_match_the_notebook_manifest(real_model_dir):
    manifest = load_manifest(real_model_dir)
    if not manifest:
        pytest.skip("deployment_manifest.json not available")
    for family, model_id in FAMILY_ALIASES.items():
        entry = manifest[FAMILIES[family]["manifest_key"]]
        spec = MODEL_REGISTRY[model_id]
        assert entry["config"] == spec["config"]
        assert (entry["truncation"], entry["max_seq_len"]) == (spec["truncation"], spec["max_seq_len"])
