"""Pydantic schemas: request validation and response models for the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AppointmentInput(BaseModel):
    """Details of one appointment, sent by the client to /predict."""

    gender: Literal["F", "M"]
    age: int = Field(ge=0, le=100)
    neighbourhood: str = Field(min_length=1)
    scholarship: int = Field(ge=0, le=1)
    hipertension: int = Field(ge=0, le=1)
    diabetes: int = Field(ge=0, le=1)
    alcoholism: int = Field(ge=0, le=1)
    handcap: int = Field(ge=0, le=4)
    sms_received: int = Field(ge=0, le=1)
    waiting_days: int = Field(ge=0, le=365)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "F",
                "age": 34,
                "neighbourhood": "JARDIM CAMBURI",
                "scholarship": 0,
                "hipertension": 0,
                "diabetes": 0,
                "alcoholism": 0,
                "handcap": 0,
                "sms_received": 1,
                "waiting_days": 21,
            }
        }
    )


class PredictionOutput(BaseModel):
    """Result returned by /predict."""

    no_show_probability: float
    prediction: int  # 1 = predicted no-show, 0 = predicted to attend
    risk_level: Literal["Low", "Medium", "High"]


class PredictionRecord(BaseModel):
    """One saved prediction, as returned by /predictions."""

    id: int
    created_at: str
    age: int
    gender: str
    neighbourhood: str
    waiting_days: int
    sms_received: int
    no_show_probability: float
    risk_level: str