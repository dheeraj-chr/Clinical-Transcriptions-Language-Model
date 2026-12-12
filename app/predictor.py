import os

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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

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
# "path" is relative to backend/models/
#   transformer -> a folder written by save_pretrained()
#   bilstm_*    -> a .pt checkpoint written by torch.save()
#
# Metrics are the *reloaded* test-set results from Section 8
# of the notebook. Set "enabled": True to serve a model.
# --------------------------------------------------

MODEL_REGISTRY = {
    "bio_clinicalbert": {
        "label": "Bio_ClinicalBERT",
        "kind": "transformer",
        "path": "bio_clinicalbert",
        "test_accuracy": 0.8818,
        "test_macro_f1": 0.8565,
        "enabled": True,
    },
    "bert_base_cased": {
        "label": "BERT-base-cased",
        "kind": "transformer",
        "path": "bert_base_cased",
        "test_accuracy": 0.8412,
        "test_macro_f1": 0.8041,
        "enabled": True,
    },
    "bilstm_attn_w2v_frozen": {
        "label": "BiLSTM + Attention (Word2Vec, frozen)",
        "kind": "bilstm_attention",
        "path": "bilstm_attn_word2vec_frozen.pt",
        "test_accuracy": 0.7466,
        "test_macro_f1": 0.6951,
        "enabled": True,
    },
    "bilstm_attn_w2v_trainable": {
        "label": "BiLSTM + Attention (Word2Vec, trainable)",
        "kind": "bilstm_attention",
        "path": "bilstm_attn_word2vec_trainable.pt",
        "test_accuracy": 0.6959,
        "test_macro_f1": 0.5815,
        "enabled": True,
    },
    "bilstm_baseline": {
        "label": "BiLSTM baseline (Word2Vec, frozen)",
        "kind": "bilstm_baseline",
        "path": "bilstm_baseline.pt",
        "test_accuracy": 0.5743,
        "test_macro_f1": 0.4887,
        "enabled": True,
    },
    # Weak ablation models, disabled by default (flip to True to serve them).
    "bilstm_attn_random_trainable": {
        "label": "BiLSTM + Attention (Random, trainable)",
        "kind": "bilstm_attention",
        "path": "bilstm_attn_random_trainable.pt",
        "test_accuracy": 0.4797,
        "test_macro_f1": 0.3715,
        "enabled": True, #switch to false if need be bc models are performing bad
    },
    "bilstm_attn_random_frozen": {
        "label": "BiLSTM + Attention (Random, frozen)",
        "kind": "bilstm_attention",
        "path": "bilstm_attn_random_frozen.pt",
        "test_accuracy": 0.3074,
        "test_macro_f1": 0.1793,
        "enabled":  True, # same case here also switch to false if need be bc models are performing bad
    },
}


# --------------------------------------------------
# BiLSTM ARCHITECTURES
# Must match the training code exactly (same layer names).
# Embedding weights are NOT passed in: they come from the
# checkpoint's state_dict, so a placeholder init is fine.
# --------------------------------------------------

class BiLSTMClassifier(nn.Module):
    """Baseline: last hidden states of a 2-layer BiLSTM."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3,
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        return self.fc(self.dropout(hidden))


class BiLSTMAttentionClassifier(nn.Module):
    """BiLSTM with packed sequences and masked attention pooling."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, pad_idx=0):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3,
        )

        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, lengths):
        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=x.size(1),
        )

        scores = self.attention(lstm_out).squeeze(-1)

        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        mask = positions >= lengths.to(x.device).unsqueeze(1)
        scores = scores.masked_fill(mask, -1e9)

        weights = torch.softmax(scores, dim=1)
        context = torch.sum(lstm_out * weights.unsqueeze(-1), dim=1)

        return self.fc(self.dropout(context))


# --------------------------------------------------
# MEDICAL SPECIALTY PREDICTOR
# --------------------------------------------------

class MedicalSpecialtyPredictor:

    def __init__(self, model_id):

        if model_id not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_id}")

        spec = MODEL_REGISTRY[model_id]

        self.model_id = model_id
        self.kind = spec["kind"]
        self.path = os.path.join(MODEL_DIR, spec["path"])

        self.model = None
        self.tokenizer = None
        self.vocab = None
        self.labels = None
        self.max_seq_len = 256
        self.pad_idx = 0
        self.unk_idx = None

        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Model file not found: {self.path}")

        if self.kind == "transformer":
            self._load_transformer()
        elif self.kind in ("bilstm_baseline", "bilstm_attention"):
            self._load_bilstm()
        else:
            raise ValueError(f"Unknown model kind: {self.kind}")

    # ----------------------------------------------
    # LOADERS
    # ----------------------------------------------

    def _load_transformer(self):

        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.path
        ).to(DEVICE)
        self.model.eval()

        id2label = self.model.config.id2label
        names = [id2label[i] for i in range(len(id2label))]

        # Older saves have generic LABEL_0 names; fall back to the known list.
        if all(str(n).startswith("LABEL_") for n in names):
            names = FALLBACK_CLASS_NAMES

        if len(names) != self.model.config.num_labels:
            raise ValueError(
                f"{self.model_id}: {len(names)} labels but model has "
                f"{self.model.config.num_labels} outputs"
            )

        self.labels = names

    def _load_bilstm(self):

        # Plain dicts/lists/tensors only, so weights_only=True is safe.
        ckpt = torch.load(self.path, map_location="cpu", weights_only=True)

        self.vocab = ckpt["vocab"]
        self.labels = ckpt["label_names"]
        self.max_seq_len = ckpt["max_seq_len"]

        if self.kind == "bilstm_baseline":
            model = BiLSTMClassifier(
                ckpt["vocab_size"],
                ckpt["embedding_dim"],
                ckpt["hidden_dim"],
                ckpt["num_classes"],
            )
        else:
            self.pad_idx = ckpt["pad_idx"]
            self.unk_idx = ckpt["unk_idx"]
            model = BiLSTMAttentionClassifier(
                ckpt["vocab_size"],
                ckpt["embedding_dim"],
                ckpt["hidden_dim"],
                ckpt["num_classes"],
                pad_idx=self.pad_idx,
            )

        model.load_state_dict(ckpt["state_dict"])
        self.model = model.to(DEVICE).eval()

    # ----------------------------------------------
    # PROBABILITIES
    # ----------------------------------------------

    def _probs_baseline(self, text):
        # Baseline was trained with out-of-vocabulary words dropped.
        tokens = word_tokenize(text.lower())
        indices = [self.vocab[t] for t in tokens if t in self.vocab]
        indices = indices[: self.max_seq_len]
        indices += [0] * (self.max_seq_len - len(indices))

        x = torch.tensor([indices], dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1)[0]

    def _probs_attention(self, text):
        # Attention models map unknown words to UNK and use true lengths.
        tokens = word_tokenize(text.lower())
        indices = [self.vocab.get(t, self.unk_idx) for t in tokens]
        indices = indices[: self.max_seq_len]

        if not indices:
            indices = [self.unk_idx]

        length = len(indices)
        indices += [self.pad_idx] * (self.max_seq_len - length)

        x = torch.tensor([indices], dtype=torch.long, device=DEVICE)
        lengths = torch.tensor([length], dtype=torch.long)

        with torch.no_grad():
            return torch.softmax(self.model(x, lengths), dim=1)[0]

    def _probs_transformer(self, text):
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.no_grad():
            return torch.softmax(self.model(**inputs).logits, dim=1)[0]

    # ----------------------------------------------
    # COMMON PREDICTION FUNCTION
    # ----------------------------------------------

    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please provide a non-empty clinical transcription.")

        if self.kind == "bilstm_baseline":
            probabilities = self._probs_baseline(text)
        elif self.kind == "bilstm_attention":
            probabilities = self._probs_attention(text)
        else:
            probabilities = self._probs_transformer(text)

        top_indices = torch.topk(
            probabilities, k=min(3, len(self.labels))
        ).indices.cpu().tolist()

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