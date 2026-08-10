from pydantic import BaseModel


class ModelPrediction(BaseModel):
    probability: float
    prediction: int
    threshold: float


class PredictionResponse(BaseModel):
    diabetes: ModelPrediction
    heart: ModelPrediction
    readmission: ModelPrediction