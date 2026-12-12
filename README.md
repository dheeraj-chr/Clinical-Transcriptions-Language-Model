
# Medical Specialty Classification from Clinical Transcriptions

## 1. Project Overview

This project investigates automated medical specialty
classification using clinical transcriptions.

We compare three NLP architectures:

- BiLSTM with custom Word2Vec embeddings
- Bio_ClinicalBERT
- BERT-base-cased

We also investigate the effect of freezing versus
fine-tuning Word2Vec embeddings.

## 2. Dataset

Dataset: MTSamples Medical Transcriptions

Input: Clinical transcription text

Output: Medical specialty classification

Preprocessing:
- Remove excluded specialty categories
- Remove missing transcriptions
- Resolve ambiguous duplicate transcriptions
- Remove specialties with fewer than 30 samples
- Normalize whitespace
- Stratified train/validation/test split

Split:
- Training: 72%
- Validation: 8%
- Testing: 20%

## 3. Model Architectures

### BiLSTM + Word2Vec
- 128-dimensional Word2Vec embeddings
- Two bidirectional LSTM layers
- Hidden dimension: 128
- Dropout: 0.3

### Bio_ClinicalBERT
- Pretrained clinical-domain Transformer
- Fine-tuned for specialty classification

### BERT-base-cased
- Pretrained general-domain Transformer
- Fine-tuned for specialty classification

## 4. Installation

pip install -r requirements.txt

## 5. Running the Demo

python demo.py --model bio_clinicalbert --text "..."

## 6. Running the API

uvicorn app.main:app --reload

API documentation:
http://127.0.0.1:8000/docs

## 7. Running Tests

pytest -v

## 8. Experimental Reproducibility

Experiments are performed using three random seeds:
42, 123, and 2026.

Results are summarized using mean and standard deviation.

## 9. Results

See results/model_comparison.csv.

## 10. Project Structure

See the project directory structure above.

## 11. Appendix

See the full project report for:
- Implementation details
- Hyperparameters
- Training procedures
- Evaluation methodology
- Team contributions
