"""Consistency of MODEL_REGISTRY and the class list."""

from app.predictor import FALLBACK_CLASS_NAMES, MODEL_REGISTRY, load_manifest

REQUIRED_KEYS = {
    "label", "kind", "family", "default_path", "enabled",
    "test_accuracy", "test_accuracy_std", "test_macro_f1", "test_macro_f1_std",
}


def test_registry_lists_the_four_deployed_models():
    assert set(MODEL_REGISTRY) == {
        "bio_clinicalbert", "bert_base_cased", "attention_bilstm", "baseline_bilstm",
    }


def test_registry_entries_are_complete():
    for model_id, spec in MODEL_REGISTRY.items():
        assert REQUIRED_KEYS <= set(spec), f"{model_id} is missing keys"
        assert spec["kind"] in {"transformer", "bilstm"}
        assert isinstance(spec["enabled"], bool)
        if spec["kind"] == "bilstm":
            assert spec["default_path"].endswith(".pt")


def test_families_and_labels_are_unique():
    families = [spec["family"] for spec in MODEL_REGISTRY.values()]
    labels = [spec["label"] for spec in MODEL_REGISTRY.values()]
    assert len(set(families)) == len(families)
    assert len(set(labels)) == len(labels)


def test_metrics_are_unset_or_valid():
    for model_id, spec in MODEL_REGISTRY.items():
        for key in ("test_accuracy", "test_macro_f1"):
            assert spec[key] is None or 0.0 <= spec[key] <= 1.0, f"{model_id}.{key}"
        for key in ("test_accuracy_std", "test_macro_f1_std"):
            assert spec[key] is None or spec[key] >= 0.0, f"{model_id}.{key}"


def test_thirteen_unique_class_names():
    assert len(FALLBACK_CLASS_NAMES) == 13
    assert len(set(FALLBACK_CLASS_NAMES)) == 13


def test_registry_matches_manifest(real_model_dir):
    manifest = load_manifest(real_model_dir)
    assert {spec["family"] for spec in MODEL_REGISTRY.values()} == set(manifest)
    for spec in MODEL_REGISTRY.values():
        expected = "transformer" if manifest[spec["family"]]["kind"] == "bert" else "bilstm"
        assert spec["kind"] == expected
