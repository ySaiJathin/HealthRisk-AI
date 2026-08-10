from pydantic import BaseModel, Field


class ModelPrediction(BaseModel):
    probability: float = Field(ge=0, le=1)
    prediction: int
    threshold: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    diabetes: ModelPrediction
    heart: ModelPrediction
    readmission: ModelPrediction
