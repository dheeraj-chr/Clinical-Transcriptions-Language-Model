"""Shared fixtures.

Most tests run against tiny, randomly initialised BiLSTM checkpoints written in the
notebook's checkpoint format, so they need no trained model files. Tests that need the
real models use `real_model_dir` and are skipped when `models/` is not set up.
"""

import os

import pytest
import torch

from app import predictor
from app.predictor import (
    BILSTM_ARCHITECTURES,
    FALLBACK_CLASS_NAMES,
    MODEL_REGISTRY,
    ensure_nltk_resources,
)

# Small vocabulary: index 0 is padding, as in the notebook.
TOY_VOCAB = {
    word: idx
    for idx, word in enumerate(
        ["chest", "pain", "heart", "knee", "fracture", "headache", "seizure",
         "kidney", "renal", "eye", "cataract", "pregnancy", "anxiety", "the", "patient"],
        start=1,
    )
}

# Every BiLSTM in the registry, written as a toy checkpoint with its registry settings.
TOY_BILSTM_IDS = [mid for mid, spec in MODEL_REGISTRY.items() if spec["kind"] == "bilstm"]
TRANSFORMER_IDS = [mid for mid, spec in MODEL_REGISTRY.items() if spec["kind"] == "transformer"]


def write_toy_bilstm(path, architecture, truncation, max_seq_len, seed=0):
    """Save a randomly initialised BiLSTM in the notebook's checkpoint format."""
    torch.manual_seed(seed)
    vocab_size, embedding_dim, hidden_dim = len(TOY_VOCAB) + 1, 8, 4
    model = BILSTM_ARCHITECTURES[architecture](
        vocab_size, embedding_dim, hidden_dim, len(FALLBACK_CLASS_NAMES)
    )
    torch.save(
        {
            "architecture": architecture,
            "config": f"{architecture}_{truncation}_{max_seq_len}",
            "truncation": truncation,
            "max_seq_len": max_seq_len,
            "state_dict": model.state_dict(),
            "vocab": TOY_VOCAB,
            "vocab_size": vocab_size,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "num_classes": len(FALLBACK_CLASS_NAMES),
            "label_names": list(FALLBACK_CLASS_NAMES),
            "pad_idx": 0,
            "best_seed": 42,
        },
        path,
    )


@pytest.fixture(scope="session", autouse=True)
def nltk_resources():
    """Make sure NLTK's tokenizer data is available before any test tokenizes text."""
    ensure_nltk_resources()


@pytest.fixture(scope="session")
def toy_model_dir(tmp_path_factory):
    """Folder with a toy checkpoint for every registered BiLSTM (no transformers)."""
    model_dir = tmp_path_factory.mktemp("models")
    for seed, model_id in enumerate(TOY_BILSTM_IDS):
        spec = MODEL_REGISTRY[model_id]
        architecture = "attention" if spec["family"] == "attention_bilstm" else "baseline"
        write_toy_bilstm(
            model_dir / spec["path"], architecture, spec["truncation"], spec["max_seq_len"], seed
        )
    return str(model_dir)


@pytest.fixture
def use_toy_models(toy_model_dir, monkeypatch):
    """Point the app's default model folder at the toy models."""
    monkeypatch.setattr(predictor, "MODEL_DIR", toy_model_dir)
    return toy_model_dir


@pytest.fixture(scope="session")
def real_model_dir():
    """The repo's models/ folder; skips the test unless every registered model is there."""
    missing = [
        spec["path"] for spec in MODEL_REGISTRY.values()
        if not os.path.exists(os.path.join(predictor.MODEL_DIR, spec["path"]))
    ]
    if missing:
        pytest.skip(f"trained models not available (missing: {', '.join(missing)})")
    return predictor.MODEL_DIR
