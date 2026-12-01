"""FastAPI app: predicts appointment no-show risk and stores every prediction.

Run from the project root:
    uvicorn src.main:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Query

from src import database
from src.schemas import AppointmentInput, PredictionOutput, PredictionRecord

BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "models" / "model.joblib")
columns = joblib.load(BASE_DIR / "models" / "columns.joblib")

# Probability cut-offs for the risk label (a business choice, easy to tune).
HIGH_RISK = 0.6
MEDIUM_RISK = 0.4


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()  # runs once when the server starts
    yield


app = FastAPI(
    title="Appointment No-Show Prediction API",
    description="Predicts the probability that a patient misses an appointment.",
    version="1.0.0",
    lifespan=lifespan,
)


def build_features(data: AppointmentInput) -> pd.DataFrame:
    """Turn one request into a single row in the exact layout used for training."""
    row = pd.DataFrame(
        [
            {
                "Gender": data.gender,
                "Age": data.age,
                "Neighbourhood": data.neighbourhood,
                "Scholarship": data.scholarship,
                "Hipertension": data.hipertension,
                "Diabetes": data.diabetes,
                "Alcoholism": data.alcoholism,
                "Handcap": data.handcap,
                "SMS_received": data.sms_received,
                "waiting_days": data.waiting_days,
            }
        ]
    )
    row = pd.get_dummies(row, dtype=int)
    # Keep only the training columns, in the same order; missing ones become 0.
    return row.reindex(columns=columns, fill_value=0)


def risk_level(probability: float) -> str:
    if probability >= HIGH_RISK:
        return "High"
    if probability >= MEDIUM_RISK:
        return "Medium"
    return "Low"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: AppointmentInput) -> PredictionOutput:
    features = build_features(data)
    probability = float(model.predict_proba(features)[0, 1])
    level = risk_level(probability)

    database.save_prediction(
        age=data.age,
        gender=data.gender,
        neighbourhood=data.neighbourhood,
        waiting_days=data.waiting_days,
        sms_received=data.sms_received,
        no_show_probability=round(probability, 4),
        risk_level=level,
    )
    return PredictionOutput(
        no_show_probability=round(probability, 4),
        prediction=int(probability >= 0.5),
        risk_level=level,
    )


@app.get("/predictions", response_model=list[PredictionRecord])
def list_predictions(limit: int = Query(20, ge=1, le=100)) -> list[dict]:
    return database.get_predictions(limit)