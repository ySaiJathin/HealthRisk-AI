
from typing import Any

from pydantic import BaseModel, Field

from backend.app.schemas.care_plan import CarePlanResponse
from backend.app.schemas.prediction import PredictionResponse


class AssessmentRequest(BaseModel):
    patient_id: int = Field(gt=0)

    diabetes: dict[str, Any]
    heart: dict[str, Any]
    readmission: dict[str, Any]


class AssessmentResponse(BaseModel):
    assessment_id: int
    patient_id: int
    prediction: PredictionResponse
    risk: dict[str, Any]
    care_plan: CarePlanResponse
