from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.predictor import MedicalSpecialtyPredictor

# src/nlp/setup.py (or src/preprocessing.py)
import nltk

def ensure_nltk_resources() -> None:
    for resource in ["punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Download NLTK resources
    ensure_nltk_resources()

    # Load models
    print("Loading models...")

    predictors["bio_clinicalbert"] = (
        MedicalSpecialtyPredictor("bio_clinicalbert")
    )

    predictors["bilstm"] = (
        MedicalSpecialtyPredictor("bilstm")
    )

    print("Available models:", list(predictors.keys()))

    yield

    # Cleanup
    predictors.clear()
app = FastAPI(
    title="Medical Specialty Classification API",
    description=(
        "Classifies clinical transcriptions into "
        "medical specialties using NLP models."
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load models once during application startup
predictors = {}


# @app.on_event("startup")
# def load_models():
#
#     predictors["bio_clinicalbert"] = (
#         MedicalSpecialtyPredictor("bio_clinicalbert")
#     )
#
#     predictors["bilstm"] = (
#         MedicalSpecialtyPredictor("bilstm")
#     )


class PredictionRequest(BaseModel):

    transcription: str = Field(
        ...,
        min_length=1,
        description="Clinical transcription to classify"
    )

    model: str = Field(
        default="bio_clinicalbert",
        description="Model used for prediction"
    )


@app.get("/")
def read_root():

    return {
        "message": "Medical Specialty Classification API",
        "available_models": list(predictors.keys())
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "loaded_models": list(predictors.keys())
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    model_name = request.model.lower()

    if model_name not in predictors:
        raise HTTPException(
            status_code=400,
            detail="Unsupported model. Choose bio_clinicalbert or bilstm."
        )

    try:

        result = predictors[model_name].predict(
            request.transcription
        )

        return {
            "model": model_name,
            **result
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Prediction failed."
        )

#use below code for debugging:-
# import traceback
#
# @app.post("/predict")
# def predict(request: PredictionRequest):
#     try:
#         model_name = request.model.lower()
#         result = predictors[model_name].predict(request.transcription)
#     except Exception as exc:
#         traceback.print_exc()
#         raise HTTPException(
#             status_code=500,
#             detail=str(exc)
#         )