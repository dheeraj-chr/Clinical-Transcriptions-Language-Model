import logging
from contextlib import asynccontextmanager

import nltk
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.predictor import MODEL_REGISTRY, MedicalSpecialtyPredictor

logger = logging.getLogger("uvicorn.error")

# Loaded once at startup: model_id -> MedicalSpecialtyPredictor
predictors = {}
failed_models = {}

# Old ids still accepted by clients
MODEL_ALIASES = {"bilstm": "bilstm_baseline"}


def ensure_nltk_resources() -> None:
    for resource in ["punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


@asynccontextmanager
async def lifespan(app: FastAPI):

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

    transcription: str = Field(
        ...,
        min_length=1,
        description="Clinical transcription to classify",
    )

    model: str = Field(
        default="bio_clinicalbert",
        description="Model id (see GET /models)",
    )


@app.get("/")
def read_root():
    return {
        "message": "Medical Specialty Classification API",
        "available_models": list(predictors.keys()),
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy" if predictors else "degraded",
        "loaded_models": list(predictors.keys()),
        "failed_models": failed_models,
    }


@app.get("/models")
def list_models():
    """Loaded models with display names and held-out test metrics."""
    return {
        "models": [
            {
                "id": model_id,
                "label": MODEL_REGISTRY[model_id]["label"],
                "kind": MODEL_REGISTRY[model_id]["kind"],
                "test_accuracy": MODEL_REGISTRY[model_id]["test_accuracy"],
                "test_macro_f1": MODEL_REGISTRY[model_id]["test_macro_f1"],
            }
            for model_id in MODEL_REGISTRY
            if model_id in predictors
        ]
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    model_name = request.model.lower()
    model_name = MODEL_ALIASES.get(model_name, model_name)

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