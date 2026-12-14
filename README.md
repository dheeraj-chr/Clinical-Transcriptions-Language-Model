# Clinical Specialty Classifier

Classifies clinical transcriptions (MTSamples) into one of 13 medical specialties. The project (CS6120 final project) compares BiLSTM models built on custom Word2Vec skip-gram embeddings with fine-tuned transformers (Bio_ClinicalBERT and BERT-base-cased), and serves the four selected models through a FastAPI backend, a Streamlit frontend and a command-line demo.

> **Research prototype only.** Predictions are not medical diagnoses and are not a substitute for clinical review.

## Results

Held-out, stratified test split (296 notes). Every configuration is trained with 3 seeds (42, 100, 2023) and reported as mean ± std; the configuration of each model family is chosen by mean validation macro-F1.

| Model | Selected configuration | Test accuracy | Test macro-F1 | Parameters | Size |
|---|---|---|---|---|---|
| Bio_ClinicalBERT | `head`, 512 | **0.877 ± 0.008** | **0.864 ± 0.011** | 108M | 434 MB |
| BERT-base-cased | `head_tail`, 512 | 0.846 ± 0.014 | 0.834 ± 0.027 | 108M | 434 MB |
| BiLSTM + Attention (skip-gram) | `head`, 512 | 0.819 ± 0.005 | 0.781 ± 0.007 | 2.35M | 9.7 MB |
| BiLSTM baseline (skip-gram) | `head_tail`, 256 | 0.705 ± 0.032 | 0.637 ± 0.040 | 2.35M | 9.7 MB |

The app serves, for each family, the checkpoint of the seed with the best validation macro-F1. Those single checkpoints score 0.882 / 0.877 (Bio_ClinicalBERT), 0.862 / 0.862 (BERT-base-cased), 0.824 / 0.774 (attention BiLSTM) and 0.736 / 0.663 (baseline) test accuracy / macro-F1. The notebook reloads them and reproduces these numbers (Section 8), and so does the app's own inference code.

Takeaways:

- Domain-specific pretraining helps: Bio_ClinicalBERT beats BERT-base-cased by about 3 macro-F1 points, with lower variance.
- The attention BiLSTM gets within about 8 macro-F1 points of Bio_ClinicalBERT with 46× fewer parameters.
- Truncation strategy matters for the attention BiLSTM (`head` 512 is clearly best) but not measurably for the transformers or the baseline. For those, `head` and `head_tail` are within the seed-to-seed spread (e.g. Bio_ClinicalBERT validation macro-F1 0.8376 vs 0.8375).
- The most common errors involve General Medicine, a catch-all class that overlaps with the others.

**Embedding ablation** (attention BiLSTM, `head` 512, 3 seeds):

| Embeddings | Test accuracy | Test macro-F1 |
|---|---|---|
| Word2Vec skip-gram, frozen (deployed) | 0.819 ± 0.005 | 0.781 ± 0.007 |
| Word2Vec skip-gram, trainable | 0.753 ± 0.015 | 0.691 ± 0.046 |
| Random, trainable | 0.555 ± 0.066 | 0.434 ± 0.076 |
| Random, frozen | 0.247 ± 0.009 | 0.080 ± 0.009 |

The skip-gram embeddings are worth about 35 macro-F1 points over random ones. Freezing them beats fine-tuning on this small training set (1062 notes). Ablation models are reported in the notebook only and are not served.

## Data and preprocessing

Source: `mtsamples.csv` (medical transcriptions).

1. Drop non-specialty or catch-all labels: Discharge Summary, SOAP / Chart / Progress Notes, Surgery, Office Notes, Letters, Consult - History and Phy., Emergency Room Reports.
2. Remove transcriptions that appear under more than one specialty, then deduplicate.
3. Drop specialties with fewer than 30 samples (this also removes Dermatology).
4. Normalize whitespace.
5. Stratified split: 80% train+val / 20% test, then 90% / 10% of the train portion for train / val (1062 / 119 / 296 notes).

The 13 resulting classes:

Cardiovascular / Pulmonary, ENT - Otolaryngology, Gastroenterology, General Medicine, Hematology - Oncology, Nephrology, Neurology, Obstetrics / Gynecology, Ophthalmology, Orthopedic, Pain Management, Psychiatry / Psychology, Urology.

## Models

**Word2Vec embeddings.** Skip-gram Word2Vec (gensim, 128-d, window 5, min_count 2, 20 epochs) trained on the lower-cased, NLTK-tokenized train split only. The embeddings are frozen in both BiLSTMs. Words outside the Word2Vec vocabulary are dropped, both in training and in the app.

**BiLSTM baseline.** 2-layer bidirectional LSTM (hidden 128 per direction, dropout 0.3); the last forward and backward hidden states feed a linear classifier.

**BiLSTM + Attention.** Same encoder with packed sequences and masked attention pooling: a learned query scores every time step, padding is masked out, and the attention-weighted sum of the BiLSTM outputs is classified.

Both BiLSTMs: Adam (lr 1e-3, weight decay 1e-5), batch size 32, up to 30 epochs with early stopping on validation macro-F1 (patience 3). Each architecture is trained with four truncation settings: `head` or `head_tail` at 256 or 512 tokens.

**Transformers.** `emilyalsentzer/Bio_ClinicalBERT` and `bert-base-cased`, fine-tuned with AdamW (lr 2e-5, weight decay 0.01), linear warmup (10%), gradient clipping at 1.0, mixed precision, batch size 8, up to 10 epochs with early stopping on validation macro-F1 (patience 2). Each is trained with two truncation settings at 512 word pieces.

**Truncation strategies.**

| Strategy | BiLSTM (max length *n*) | Transformers (512 word pieces) |
|---|---|---|
| `head` | first *n* tokens | first 512 |
| `head_tail` | first *n*/2 and last *n*/2 tokens | first 128 and last 384 |

The app applies the strategy each deployed model was trained with: BiLSTMs read it from their checkpoint, transformers from `deployment_manifest.json`.

## Repository layout

```
.
├── app/
│   ├── main.py              # FastAPI app
│   ├── predictor.py         # model registry, input encoding, inference
│   └── sample_notes.py      # synthetic notes for the demo and tests
├── frontend/
│   └── streamlit_app.py     # Streamlit UI (talks to the API)
├── notebooks/               # training notebook (Colab)
├── tests/                   # pytest suite
├── models/                  # trained models (not in git, see below)
├── demo.py                  # command-line demo
├── pytest.ini
└── requirements.txt
```

All commands below are run from the repo root.

## Setup

Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

NLTK's `punkt` and `punkt_tab` tokenizers are downloaded automatically on first run.

### Model files

The trained models are not in git (the two transformers are about 434 MB each).

<!-- TODO: add the download link (Google Drive or Hugging Face Hub). -->

1. Download the models folder: **link TBD**.
2. Put these files in `models/` at the repo root (or symlink `models` to the downloaded folder):

```
models/
├── deployment_manifest.json        # which files to load and how to truncate
├── baseline_bilstm.pt
├── attention_bilstm.pt
├── bio_clinicalbert_head/
└── bert-base-cased_head_tail/
```

The notebook writes these to its `MODEL_DIR` on Google Drive (Section 6 saves the models, Section 7 the manifest). It also saves the other truncation variants and one checkpoint per BiLSTM configuration; the app needs only the five items above. The transformer folder names follow the selected truncation strategy, and the app finds them through the manifest.

A missing model is skipped at startup (the API logs the error and keeps running), and `/health` lists the models that failed to load.

## Running

Backend:

```bash
uvicorn app.main:app --reload
```

Models load once at startup. If you add or change model files, **restart uvicorn**; the reloader only watches `.py` files.

Frontend (new terminal):

```bash
streamlit run frontend/streamlit_app.py
```

The frontend expects the API at `http://127.0.0.1:8000` (change `API_URL` at the top of `streamlit_app.py`) and builds its model list from the API, so it always matches what the backend loaded.

Frontend pages: **Single Prediction**, **Model Comparison**, **Batch Inference** (CSV with a `transcription` column), **Model Performance**, **Prediction History**.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status, loaded models, models that failed to load |
| `GET /models` | Loaded models with labels, truncation settings and test metrics |
| `POST /predict` | Classify one transcription |

Model ids: `bio_clinicalbert` (default), `bert_base_cased`, `attention_bilstm`, `baseline_bilstm`.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transcription": "Chest pain radiating to the left arm with shortness of breath. ECG shows ST elevation in V2-V4 and troponin is elevated.", "model": "bio_clinicalbert"}'
```

Response:

```json
{
  "model": "bio_clinicalbert",
  "predicted_specialty": "Cardiovascular / Pulmonary",
  "confidence": 0.8398,
  "top_predictions": [
    {"specialty": "Cardiovascular / Pulmonary", "confidence": 0.8398},
    {"specialty": "Pain Management", "confidence": 0.0423},
    {"specialty": "Psychiatry / Psychology", "confidence": 0.0241}
  ]
}
```

Very short notes are harder: the models were trained on full transcriptions (median about 470 tokens), so a one-line note can land in General Medicine.

Errors: `400` for an unknown or unloaded model or a blank transcription, `422` for a missing or empty `transcription` field, `500` if inference fails.

Models are registered in `MODEL_REGISTRY` in `app/predictor.py`; set `"enabled": False` to stop serving one.

## Demo

`demo.py` runs the models without the API, on predefined notes or on your own text:

```bash
python demo.py                                      # all models on the 10 sample notes
python demo.py --models bio_clinicalbert baseline_bilstm
python demo.py --no-headers                         # strip 'SUBJECTIVE:'-style headers first
python demo.py --text "Patient has chest pain radiating to the left arm."
python demo.py --file note.txt --models bio_clinicalbert
```

The sample notes (`app/sample_notes.py`) are synthetic: nine cover trained specialties and one (Dermatology) is deliberately out of scope.

## Tests

```bash
pytest
```

| File | Covers |
|---|---|
| `tests/test_encoding.py` | `head` / `head_tail` truncation for BiLSTMs and transformers, padding, dropping unknown words |
| `tests/test_predictor.py` | Loading checkpoints, truncation read from the checkpoint or manifest, 13 labels, output format, probabilities summing to 1, padding ignored by the attention model, error cases |
| `tests/test_registry.py` | Registry entries, metrics ranges, class list, registry vs manifest |
| `tests/test_api.py` | `/`, `/health`, `/models`, `/predict` and its error cases (FastAPI `TestClient`) |
| `tests/test_sample_notes.py` | `strip_headers`, sample labels |
| `tests/test_real_models.py` | The downloaded models: load, 13 classes, probabilities, transformer input length |

Most tests use small randomly initialised BiLSTM checkpoints in the notebook's format, so they run without the trained models. Tests that need the trained models are **skipped** when `models/` is not set up.

## Notebook outline

`notebooks/CS6120_Final_Project_Notebook.ipynb` (run on Colab with a GPU):

1. Imports and global setup (run flags, Google Drive paths, seeds)
2. Data preprocessing and stratified splits
3. BiLSTMs with skip-gram Word2Vec embeddings: truncation × length grid over 3 seeds, length-bracket error analysis, embedding ablation
4. Bio_ClinicalBERT and BERT-base-cased: `head` vs `head_tail` over 3 seeds
5. Combined statistics and model selection
6. Saving the selected models
7. Inference with the saved models (writes `deployment_manifest.json`)
8. Reloading checkpoints and replicating test metrics
9. Unit tests

## Limitations

- Only 13 specialties. Notes from other specialties (e.g. Dermatology, dropped for having fewer than 30 samples) are forced into one of the 13 classes.
- Some classes overlap clinically (e.g. Urology vs Nephrology, General Medicine as a catch-all, Cardiovascular and Pulmonary merged), which limits achievable accuracy.
- MTSamples is a small, public set of transcriptions; results may not transfer to real clinical notes.
- Long notes are truncated (BiLSTMs to 256 or 512 tokens, transformers to 512 word pieces), so part of the note is not seen.
- Confidence values are raw softmax scores, not calibrated probabilities.
- 3 seeds on a single split: differences smaller than the seed-to-seed spread may be noise.
