"""Model registry, input encoding and inference for the deployed specialty classifiers.

The training notebook saves four models plus `deployment_manifest.json` into one folder,
which this app reads from `models/` at the repo root:

    models/
    ├── deployment_manifest.json      # per model: path, truncation strategy, max length
    ├── baseline_bilstm.pt            # torch.save() checkpoint
    ├── attention_bilstm.pt           # torch.save() checkpoint
    ├── bio_clinicalbert_<strategy>/  # save_pretrained() folder
    └── bert-base-cased_<strategy>/   # save_pretrained() folder

Encoding mirrors the notebook (`encode_for_bilstm`, `encode_for_bert`) exactly, so the
app sees the same inputs the models were trained and evaluated on.
"""

import json
import os

import nltk
import torch
import torch.nn as nn
from nltk.tokenize import word_tokenize
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MANIFEST_FILE = "deployment_manifest.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

TRUNCATION_STRATEGIES = ("head", "head_tail")

# BERT inputs are capped at 512 word pieces; head_tail keeps the first 128 and last 384.
BERT_MAX_LEN = 512
BERT_HEAD_TOKENS = 128
BERT_TAIL_TOKENS = BERT_MAX_LEN - BERT_HEAD_TOKENS

# Only used if a saved transformer has generic LABEL_0 ... names.
# Must match label_names_13 from the training notebook exactly.
FALLBACK_CLASS_NAMES = [
    "Cardiovascular / Pulmonary",
    "ENT - Otolaryngology",
    "Gastroenterology",
    "General Medicine",
    "Hematology - Oncology",
    "Nephrology",
    "Neurology",
    "Obstetrics / Gynecology",
    "Ophthalmology",
    "Orthopedic",
    "Pain Management",
    "Psychiatry / Psychology",
    "Urology",
]

# --------------------------------------------------
# MODEL REGISTRY
#
# One entry per deployed model. "family" is the model's key in
# deployment_manifest.json, which supplies the saved path and the
# truncation setting. "default_path" (relative to models/) is used
# when the manifest has no entry for the model.
#
# Metrics: held-out test split, mean and sample std over 3 seeds
# for the selected configuration (notebook Section 5). The served
# checkpoint is the seed with the best validation macro-F1.
# --------------------------------------------------

MODEL_REGISTRY = {
    "bio_clinicalbert": {
        "label": "Bio_ClinicalBERT",
        "kind": "transformer",
        "family": "Bio_ClinicalBERT",
        "default_path": None,  # folder name depends on the selected strategy
        "test_accuracy": 0.8773,
        "test_accuracy_std": 0.0078,
        "test_macro_f1": 0.8644,
        "test_macro_f1_std": 0.0112,
        "enabled": True,
    },
    "bert_base_cased": {
        "label": "BERT-base-cased",
        "kind": "transformer",
        "family": "bert-base-cased",
        "default_path": None,
        "test_accuracy": 0.8457,
        "test_accuracy_std": 0.0141,
        "test_macro_f1": 0.8341,
        "test_macro_f1_std": 0.0269,
        "enabled": True,
    },
    "attention_bilstm": {
        "label": "BiLSTM + Attention (Word2Vec skip-gram)",
        "kind": "bilstm",
        "family": "Attention BiLSTM",
        "default_path": "attention_bilstm.pt",
        "test_accuracy": 0.8187,
        "test_accuracy_std": 0.0052,
        "test_macro_f1": 0.7811,
        "test_macro_f1_std": 0.0073,
        "enabled": True,
    },
    "baseline_bilstm": {
        "label": "BiLSTM baseline (Word2Vec skip-gram)",
        "kind": "bilstm",
        "family": "Baseline BiLSTM",
        "default_path": "baseline_bilstm.pt",
        "test_accuracy": 0.7050,
        "test_accuracy_std": 0.0321,
        "test_macro_f1": 0.6369,
        "test_macro_f1_std": 0.0402,
        "enabled": True,
    },
}


def ensure_nltk_resources():
    """Download NLTK's punkt tokenizers on first use (needed by `word_tokenize`)."""
    for resource in ["punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def load_manifest(model_dir=None):
    """Read `deployment_manifest.json` from `model_dir`.

    Returns:
        dict keyed by model family ("Baseline BiLSTM", "Bio_ClinicalBERT", ...), or an
        empty dict when the manifest does not exist.
    """
    path = os.path.join(model_dir or MODEL_DIR, MANIFEST_FILE)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------
# INPUT ENCODING
# Same steps as the notebook's encode_for_bilstm / encode_for_bert.
# --------------------------------------------------

def _check_strategy(strategy):
    """Raise ValueError for a truncation strategy the models were not trained with."""
    if strategy not in TRUNCATION_STRATEGIES:
        raise ValueError(
            f"Unknown truncation strategy '{strategy}'. "
            f"Expected one of: {', '.join(TRUNCATION_STRATEGIES)}"
        )


def truncate_and_pad(indices, strategy, max_len, pad_idx=0):
    """Fit a list of token ids to exactly `max_len` positions.

    Args:
        indices: token ids (unknown words already removed).
        strategy: "head" keeps the first `max_len` ids; "head_tail" keeps the first and
            last `max_len // 2` ids.
        max_len: target sequence length.
        pad_idx: id appended to short sequences.

    Returns:
        list of `max_len` ids.
    """
    _check_strategy(strategy)

    if len(indices) > max_len:
        if strategy == "head":
            return indices[:max_len]
        half = max_len // 2
        return indices[:half] + indices[-half:]

    return indices + [pad_idx] * (max_len - len(indices))


def encode_for_bilstm(text, vocab, strategy, max_len, pad_idx=0):
    """Turn raw text into BiLSTM input ids.

    Lower-cases and NLTK-tokenizes the text, drops words that are not in the
    checkpoint's Word2Vec vocabulary (as in training), then truncates or pads.

    Returns:
        list of `max_len` ids.
    """
    indices = [vocab[word] for word in word_tokenize(text.lower()) if word in vocab]
    return truncate_and_pad(indices, strategy, max_len, pad_idx)


def encode_for_bert(text, tokenizer, strategy):
    """Turn raw text into transformer inputs with the training truncation.

    "head" keeps the first 512 word pieces. "head_tail" tokenizes the whole note and,
    if it is longer than 512, keeps the first 128 and last 384 positions, so [CLS]
    and [SEP] are preserved.

    Returns:
        dict of lists (input_ids, attention_mask and, if the tokenizer makes them,
        token_type_ids).
    """
    _check_strategy(strategy)

    if strategy == "head":
        return dict(tokenizer(text, truncation=True, max_length=BERT_MAX_LEN))

    full = tokenizer(text, truncation=False)
    return {
        key: (
            values[:BERT_HEAD_TOKENS] + values[-BERT_TAIL_TOKENS:]
            if len(values) > BERT_MAX_LEN
            else values
        )
        for key, values in full.items()
    }


# --------------------------------------------------
# BiLSTM ARCHITECTURES
# Copied from the training notebook (same layer names, so the
# saved state_dicts load). Embedding weights come from the
# checkpoint's state_dict, so they are not passed in here.
# --------------------------------------------------

class BiLSTMClassifier(nn.Module):
    """Baseline: 2-layer BiLSTM whose last forward and backward hidden states are classified.

    Sequences are not packed, so right-padding is read by the LSTM (as in training).

    Args:
        vocab_size: rows in the embedding table (vocabulary + padding index 0).
        embedding_dim: Word2Vec vector size.
        hidden_dim: LSTM hidden size per direction.
        num_classes: number of specialties.
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embedding.weight.requires_grad = False

        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=2,
            bidirectional=True, batch_first=True, dropout=0.3,
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        """Map token ids (batch, seq_len) to class logits (batch, num_classes)."""
        embedded = self.embedding(x)
        _, (hn, _) = self.lstm(embedded)
        hidden = torch.cat((hn[-2, :, :], hn[-1, :, :]), dim=1)
        return self.fc(self.dropout(hidden))


class AttentionBiLSTM(nn.Module):
    """2-layer BiLSTM with packed sequences and masked attention pooling.

    A single learned query scores every time step; padding positions (id 0) are masked
    out before the softmax, and the attention-weighted sum of BiLSTM outputs is classified.

    Args: same as `BiLSTMClassifier`.
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embedding.weight.requires_grad = False

        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=2,
            bidirectional=True, batch_first=True, dropout=0.3,
        )
        self.attention_query = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        """Map token ids (batch, seq_len) to class logits (batch, num_classes)."""
        mask = x != 0
        seq_lengths = mask.sum(dim=1).clamp(min=1).cpu()

        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded, seq_lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.size(1)
        )

        scores = self.attention_query(lstm_out).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)

        context = torch.sum(lstm_out * weights, dim=1)
        return self.fc(self.dropout(context))


BILSTM_ARCHITECTURES = {"baseline": BiLSTMClassifier, "attention": AttentionBiLSTM}


# --------------------------------------------------
# MEDICAL SPECIALTY PREDICTOR
# --------------------------------------------------

class MedicalSpecialtyPredictor:
    """Loads one registered model and classifies transcriptions with it.

    Args:
        model_id: key of `MODEL_REGISTRY`.
        model_dir: folder holding the saved models and manifest (default: `MODEL_DIR`).

    Raises:
        ValueError: unknown model id, kind or truncation strategy.
        FileNotFoundError: the model's files are missing.
    """

    def __init__(self, model_id, model_dir=None):
        if model_id not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_id}")

        spec = MODEL_REGISTRY[model_id]
        model_dir = model_dir or MODEL_DIR
        deployed = load_manifest(model_dir).get(spec["family"], {})

        relative_path = deployed.get("path") or spec["default_path"]
        if relative_path is None:
            raise FileNotFoundError(
                f"{model_id}: no '{spec['family']}' entry in "
                f"{os.path.join(model_dir, MANIFEST_FILE)}"
            )

        self.model_id = model_id
        self.kind = spec["kind"]
        self.path = os.path.join(model_dir, relative_path)
        self.truncation = deployed.get("truncation")
        self.max_seq_len = deployed.get("max_seq_len")

        self.model = None
        self.tokenizer = None
        self.vocab = None
        self.labels = None
        self.pad_idx = 0

        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Model file not found: {self.path}")

        if self.kind == "transformer":
            self._load_transformer()
        elif self.kind == "bilstm":
            self._load_bilstm()
        else:
            raise ValueError(f"Unknown model kind: {self.kind}")

        _check_strategy(self.truncation)

    # ----------------------------------------------
    # LOADERS
    # ----------------------------------------------

    def _load_transformer(self):
        """Load a save_pretrained() folder; truncation comes from the manifest (default: head)."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).to(DEVICE)
        self.model.eval()

        self.truncation = self.truncation or "head"
        self.max_seq_len = BERT_MAX_LEN

        id2label = self.model.config.id2label
        names = [id2label[i] for i in range(len(id2label))]

        # Older saves have generic LABEL_0 names; fall back to the known list.
        if all(str(name).startswith("LABEL_") for name in names):
            names = FALLBACK_CLASS_NAMES

        if len(names) != self.model.config.num_labels:
            raise ValueError(
                f"{self.model_id}: {len(names)} labels but model has "
                f"{self.model.config.num_labels} outputs"
            )

        self.labels = list(names)

    def _load_bilstm(self):
        """Rebuild a BiLSTM from its checkpoint; truncation and vocabulary come from the checkpoint."""
        # Plain dicts/lists/tensors only, so weights_only=True is safe.
        ckpt = torch.load(self.path, map_location="cpu", weights_only=True)

        architecture = ckpt["architecture"]
        if architecture not in BILSTM_ARCHITECTURES:
            raise ValueError(f"{self.model_id}: unknown BiLSTM architecture '{architecture}'")

        self.vocab = ckpt["vocab"]
        self.labels = list(ckpt["label_names"])
        self.pad_idx = ckpt.get("pad_idx", 0)
        self.truncation = ckpt["truncation"]
        self.max_seq_len = ckpt["max_seq_len"]

        model = BILSTM_ARCHITECTURES[architecture](
            ckpt["vocab_size"],
            ckpt["embedding_dim"],
            ckpt["hidden_dim"],
            ckpt["num_classes"],
        )
        model.load_state_dict(ckpt["state_dict"])
        self.model = model.to(DEVICE).eval()

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    def probabilities(self, text):
        """Softmax probabilities over all classes for one transcription.

        Returns:
            1-D float tensor of length `len(self.labels)`, on the CPU.
        """
        with torch.no_grad():
            if self.kind == "bilstm":
                ids = encode_for_bilstm(
                    text, self.vocab, self.truncation, self.max_seq_len, self.pad_idx
                )
                x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
                logits = self.model(x)
            else:
                encoded = encode_for_bert(text, self.tokenizer, self.truncation)
                inputs = {
                    key: torch.tensor([values], device=DEVICE)
                    for key, values in encoded.items()
                }
                logits = self.model(**inputs).logits

        return torch.softmax(logits.float(), dim=-1)[0].cpu()

    def predict(self, text):
        """Classify one transcription.

        Returns:
            dict with "predicted_specialty", its "confidence", and "top_predictions"
            (the 3 most likely specialties with their confidences).

        Raises:
            ValueError: `text` is not a non-empty string.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide a non-empty clinical transcription.")

        probabilities = self.probabilities(text)

        top_indices = torch.topk(
            probabilities, k=min(3, len(self.labels))
        ).indices.tolist()

        predicted_idx = top_indices[0]

        return {
            "predicted_specialty": self.labels[predicted_idx],
            "confidence": round(probabilities[predicted_idx].item(), 4),
            "top_predictions": [
                {
                    "specialty": self.labels[idx],
                    "confidence": round(probabilities[idx].item(), 4),
                }
                for idx in top_indices
            ],
        }
