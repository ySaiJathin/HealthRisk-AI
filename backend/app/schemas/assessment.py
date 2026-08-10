from typing import Any

from pydantic import BaseModel, Field


class AssessmentRequest(BaseModel):
    patient_id: int = Field(gt=0)

    diabetes: dict[str, Any]
    heart: dict[str, Any]
    readmission: dict[str, Any]