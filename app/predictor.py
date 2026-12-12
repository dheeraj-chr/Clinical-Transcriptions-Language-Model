
import os
import torch
import torch.nn as nn
import nltk

from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification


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

MAX_SEQ_LEN = 256
NUM_CLASSES = 13

# IMPORTANT:
# This order must exactly match label_names_13 from your notebook.
CLASS_NAMES = [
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
    "Urology"
]


# --------------------------------------------------
# BiLSTM MODEL
# Must match the training architecture exactly.
# --------------------------------------------------

class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_classes,
        pretrained_embeddings
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.embedding.weight.data.copy_(
            torch.as_tensor(pretrained_embeddings, dtype=torch.float32)
        )

        self.embedding.weight.requires_grad = False

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):

        embedded = self.embedding(x)

        _, (hidden, _) = self.lstm(embedded)

        hidden = torch.cat(
            (hidden[-2, :, :], hidden[-1, :, :]),
            dim=1
        )

        return self.fc(self.dropout(hidden))


# --------------------------------------------------
# MEDICAL SPECIALTY PREDICTOR
# --------------------------------------------------

class MedicalSpecialtyPredictor:

    def __init__(self, model_type="bio_clinicalbert"):

        self.model_type = model_type
        self.labels = CLASS_NAMES

        self.model = None
        self.tokenizer = None
        self.vocab = None

        if model_type in ["bio_clinicalbert", "bert_base_cased"]:
            self._load_transformer()

        elif model_type == "bilstm":
            self._load_bilstm()

        else:
            raise ValueError(f"Unknown model type: {model_type}")

    # ----------------------------------------------
    # LOAD TRANSFORMER
    # ----------------------------------------------

    def _load_transformer(self):

        model_path = os.path.join(MODEL_DIR, self.model_type)

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model directory not found: {model_path}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path
        ).to(DEVICE)

        self.model.eval()

    # ----------------------------------------------
    # LOAD BiLSTM
    # ----------------------------------------------

    def _load_bilstm(self):

        model_path = os.path.join(MODEL_DIR, "bilstm_model.pt")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"BiLSTM checkpoint not found: {model_path}"
            )

        # This is your own trusted checkpoint.
        checkpoint = torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=False
        )

        self.vocab = checkpoint["vocab"]

        embedding_matrix = torch.as_tensor(
            checkpoint["embedding_matrix"],
            dtype=torch.float32
        )

        self.model = BiLSTMClassifier(
            vocab_size=checkpoint["vocab_size"],
            embedding_dim=checkpoint["embedding_dim"],
            hidden_dim=128,
            num_classes=NUM_CLASSES,
            pretrained_embeddings=embedding_matrix
        ).to(DEVICE)

        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    # ----------------------------------------------
    # BiLSTM PREDICTION
    # ----------------------------------------------

    def _predict_bilstm(self, text):

        tokens = word_tokenize(text.lower())

        indices = [
            self.vocab[word]
            for word in tokens
            if word in self.vocab
        ]

        indices = indices[:MAX_SEQ_LEN]

        indices += [0] * (MAX_SEQ_LEN - len(indices))

        input_tensor = torch.tensor(
            [indices],
            dtype=torch.long
        ).to(DEVICE)

        with torch.no_grad():

            logits = self.model(input_tensor)

            probabilities = torch.softmax(logits, dim=1)[0]

        return probabilities

    # ----------------------------------------------
    # TRANSFORMER PREDICTION
    # ----------------------------------------------

    def _predict_transformer(self, text):

        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

        return probabilities

    # ----------------------------------------------
    # COMMON PREDICTION FUNCTION
    # ----------------------------------------------

    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Please provide a non-empty clinical transcription."
            )

        if self.model_type == "bilstm":
            probabilities = self._predict_bilstm(text)
        else:
            probabilities = self._predict_transformer(text)

        top_indices = torch.topk(
            probabilities,
            k=min(3, len(self.labels))
        ).indices.cpu().tolist()

        predicted_idx = top_indices[0]

        return {
            "predicted_specialty": self.labels[predicted_idx],
            "confidence": round(
                probabilities[predicted_idx].item(), 4
            ),
            "top_predictions": [
                {
                    "specialty": self.labels[idx],
                    "confidence": round(
                        probabilities[idx].item(), 4
                    )
                }
                for idx in top_indices
            ]
        }
