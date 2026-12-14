"""FastAPI backend that serves the deployed specialty classifiers.

Run from the repo root:

    uvicorn app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.predictor import (
    FAMILIES,
    MODEL_REGISTRY,
    MedicalSpecialtyPredictor,
    ensure_nltk_resources,
    resolve_model_id,
)

logger = logging.getLogger("uvicorn.error")

# Loaded once at startup: model_id -> MedicalSpecialtyPredictor
predictors = {}
failed_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every enabled model once at startup and release them at shutdown.

    A model that fails to load is recorded in `failed_models` (shown by /health)
    instead of stopping the API.
    """
    ensure_nltk_resources()

    logger.info("Loading models...")

    for model_id, spec in MODEL_REGISTRY.items():

        if not spec["enabled"]:
            continue

        try:
            predictors[model_id] = MedicalSpecialtyPredictor(model_id)
            logger.info("Loaded %s", model_id)

        except Exception as exc:
            # One missing/broken file should not take the whole API down.
            failed_models[model_id] = str(exc)
            logger.error("Could not load %s: %s", model_id, exc)

    logger.info("Available models: %s", list(predictors.keys()))

    yield

    predictors.clear()
    failed_models.clear()


app = FastAPI(
    title="Medical Specialty Classification API",
    description=(
        "Classifies clinical transcriptions into "
        "medical specialties using NLP models."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    """Body of POST /predict."""

    transcription: str = Field(
        ...,
        min_length=1,
        description="Clinical transcription to classify",
    )

    model: str = Field(
        default="bio_clinicalbert",
        description=(
            "Model id (see GET /models), or a family id such as "
            "'bio_clinicalbert' for that family's best model"
        ),
    )


@app.get("/")
def read_root():
    """Short API description and the ids of the loaded models."""
    return {
        "message": "Medical Specialty Classification API",
        "available_models": list(predictors.keys()),
    }


@app.get("/health")
def health_check():
    """API status: "healthy" if at least one model loaded, plus loaded and failed models."""
    return {
        "status": "healthy" if predictors else "degraded",
        "loaded_models": list(predictors.keys()),
        "failed_models": failed_models,
    }


@app.get("/models")
def list_models():
    """Loaded models, grouped by family, with their truncation settings and metrics.

    Each entry has the model's id, display label, family, `best_in_family` (the
    configuration selected by validation macro-F1), and validation / test metrics
    (mean and std over 3 seeds).
    """
    fields = (
        "label", "kind", "family", "config", "truncation", "max_seq_len", "best_in_family",
        "val_macro_f1", "val_macro_f1_std", "test_accuracy", "test_accuracy_std",
        "test_macro_f1", "test_macro_f1_std",
    )
    return {
        "models": [
            {
                "id": model_id,
                **{field: MODEL_REGISTRY[model_id][field] for field in fields},
                "family_label": FAMILIES[MODEL_REGISTRY[model_id]["family"]]["label"],
            }
            for model_id in MODEL_REGISTRY
            if model_id in predictors
        ]
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    """Classify one transcription with the requested model.

    `model` is a model id from /models, or a bare family id (e.g. "attention_bilstm")
    meaning that family's best configuration; the response names the model used.

    Returns the model id, the predicted specialty, its confidence and the top 3
    predictions. Responds 400 for an unknown or unloaded model or a blank
    transcription, 422 for an empty or missing transcription field, and 500 if
    inference fails.
    """
    model_name = resolve_model_id(request.model)

    if model_name not in predictors:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported model '{request.model}'. "
                f"Choose one of: {', '.join(predictors)}"
            ),
        )

    try:
        result = predictors[model_name].predict(request.transcription)

        return {"model": model_name, **result}

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        logger.exception("Prediction failed for model %s", model_name)
        raise HTTPException(status_code=500, detail="Prediction failed.")