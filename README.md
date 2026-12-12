# Clinical Specialty Classifier

Classifies clinical transcriptions (MTSamples) into one of 13 medical specialties. The project (CS6120 final project) compares BiLSTM models trained on custom Word2Vec embeddings with fine-tuned transformers, and serves them through a FastAPI backend and a Streamlit frontend.

> **Research prototype only.** Predictions are not medical diagnoses and are not a substitute for clinical review.

## Results

Held-out test split (stratified). Numbers are from reloading the saved checkpoints and re-evaluating them (notebook Section 8).

| Model | Embeddings | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Bio_ClinicalBERT (fine-tuned) | pretrained | 0.882 | 0.857 |
| BERT-base-cased (fine-tuned) | pretrained | 0.841 | 0.804 |
| BiLSTM + Attention | Word2Vec, frozen | 0.747 | 0.695 |
| BiLSTM + Attention | Word2Vec, trainable | 0.696 | 0.582 |
| BiLSTM baseline | Word2Vec, frozen | 0.574 | 0.489 |
| BiLSTM + Attention | Random, trainable | 0.480 | 0.372 |
| BiLSTM + Attention | Random, frozen | 0.307 | 0.179 |

Takeaways:

- Domain-specific pretraining helps: Bio_ClinicalBERT beats BERT-base-cased.
- Both transformers clearly beat every BiLSTM.
- Among LSTMs, Word2Vec trained on the corpus matters far more than the other choices: random embeddings perform poorly whether frozen or trainable.
- Freezing the Word2Vec embeddings beat fine-tuning them on this small dataset.
- The attention BiLSTM improves on the baseline, but it also adds packed sequences, UNK handling and gradient clipping, so the gain is not purely from attention.

## Data and preprocessing

Source: `mtsamples.csv` (medical transcriptions).

1. Drop non-specialty or catch-all labels: Discharge Summary, SOAP / Chart / Progress Notes, Surgery, Office Notes, Letters, Consult - History and Phy., Emergency Room Reports.
2. Remove transcriptions that appear under more than one specialty, then deduplicate.
3. Drop specialties with fewer than 30 samples (this also removes Dermatology).
4. Normalize whitespace.
5. Stratified split: 80% train+val / 20% test, then 90% / 10% of the train portion for train / val (about 72 / 8 / 20 overall).

The 13 resulting classes:

Cardiovascular / Pulmonary, ENT - Otolaryngology, Gastroenterology, General Medicine, Hematology - Oncology, Nephrology, Neurology, Obstetrics / Gynecology, Ophthalmology, Orthopedic, Pain Management, Psychiatry / Psychology, Urology.

## Models

**BiLSTM baseline.** Word2Vec (128-d, window 5, min_count 2, 20 epochs, trained on the train split only), frozen embeddings, 2-layer bidirectional LSTM (hidden 128, dropout 0.3), final hidden states for classification. Max length 256, out-of-vocabulary words dropped.

**BiLSTM + Attention (ablation).** Same encoder, plus packed sequences, an UNK token, masked attention pooling and gradient clipping. Four embedding variants: Word2Vec or random initialisation, each frozen or trainable.

**Transformers.** `emilyalsentzer/Bio_ClinicalBERT` and `bert-base-cased`, fine-tuned with AdamW (lr 2e-5), linear warmup, mixed precision, batch size 8, max length 512, up to 5 epochs with early stopping on validation macro-F1.

All models select their best checkpoint by validation macro-F1.

## Repository layout

```
.
├── notebook / CS6120_..._FINALE.py     # training, evaluation, saving (Colab)
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI app
│   │   ├── predictor.py                # model registry + inference
│   │   └── sample_notes.py             # synthetic notes for tests/demo
│   ├── models/                         # saved checkpoints (not in git)
│   ├── tests/                          # pytest suite
│   ├── demo.py                         # CLI demo
│   └── pytest.ini
└── frontend/
    └── streamlit_app.py
```

Adjust the paths in the commands below if your layout differs.

## Setup

```bash
pip install torch transformers nltk fastapi uvicorn streamlit requests pandas pytest httpx
```

`httpx` is only needed for the API tests. NLTK's `punkt` and `punkt_tab` tokenizers are downloaded automatically on first run.

### Model files

Train with the notebook, which saves everything to `clinical_classification_models/` on Google Drive. Copy these into `backend/models/`:

```
backend/models/
├── bio_clinicalbert/                      # folder (save_pretrained)
├── bert_base_cased/                       # folder (save_pretrained)
├── bilstm_baseline.pt
├── bilstm_attn_word2vec_frozen.pt
├── bilstm_attn_word2vec_trainable.pt
├── bilstm_attn_random_trainable.pt
└── bilstm_attn_random_frozen.pt
```

A missing model is skipped at startup (the API logs the error and keeps running); `/health` lists failed models.

## Running

Backend (from `backend/`):

```bash
uvicorn app.main:app --reload
```

Models load once at startup. If you add or change model files, **restart uvicorn**; the reloader only watches `.py` files.

Frontend (new terminal):

```bash
streamlit run frontend/streamlit_app.py
```

The app expects the API at `http://127.0.0.1:8000` (change `API_URL` at the top of `streamlit_app.py`). It builds its model list from the API, so it always matches what the backend loaded.

Frontend pages: **Single Prediction**, **Model Comparison**, **Batch Inference** (CSV with a `transcription` column), **Model Performance**, **Prediction History**.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status, loaded models, models that failed to load |
| `GET /models` | Loaded models with labels and test metrics |
| `POST /predict` | Classify one transcription |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transcription": "Chest pain radiating to the left arm with shortness of breath.", "model": "bio_clinicalbert"}'
```

Response:

```json
{
  "model": "bio_clinicalbert",
  "predicted_specialty": "Cardiovascular / Pulmonary",
  "confidence": 0.97,
  "top_predictions": [
    {"specialty": "Cardiovascular / Pulmonary", "confidence": 0.97},
    {"specialty": "General Medicine", "confidence": 0.01},
    {"specialty": "Pain Management", "confidence": 0.01}
  ]
}
```

(Values are illustrative.) Model ids: `bio_clinicalbert`, `bert_base_cased`, `bilstm_attn_w2v_frozen`, `bilstm_attn_w2v_trainable`, `bilstm_baseline`, `bilstm_attn_random_trainable`, `bilstm_attn_random_frozen`. The old id `bilstm` is an alias for `bilstm_baseline`.

Models are enabled or disabled in `MODEL_REGISTRY` in `backend/app/predictor.py` (`"enabled": True/False`).

## Tests and demo
to be completed...

The tests check class-order consistency, output schema, determinism, rejection of empty input, robustness to unusual input (very long, gibberish, non-English), API behaviour, and a loose accuracy floor on the synthetic notes for the transformers. Missing model files cause skips, not failures.

## Notebook outline

1. Imports and setup
2. Data preprocessing and splits
3. BiLSTM baseline, then the attention BiLSTM embedding ablation
4. Transformer fine-tuning
5. Combined comparison tables and plots
6. Saving models and checkpoints
7. Inference with saved models
8. Reloading checkpoints and replicating test metrics

## Limitations

- Only 13 specialties. Notes from other specialties (e.g. Dermatology, dropped for having fewer than 30 samples) are forced into one of the 13 classes.
- Some classes overlap clinically (e.g. Urology vs Nephrology, General Medicine as a catch-all, Cardiovascular and Pulmonary merged), which limits achievable accuracy.
- MTSamples is a small, public set of transcriptions; results may not transfer to real clinical notes.
- Transformer input is truncated to 512 tokens and LSTM input to 256.
- Confidence values are raw softmax scores, not calibrated probabilities.
- Single seed, single split: differences of a few points between close models may be noise. The BiLSTM baseline's training loop is not fully seeded, so re-running it can change its numbers.