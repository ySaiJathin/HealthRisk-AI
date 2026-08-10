
from typing import Any

from backend.app.services.ai_client import AIClient


class PredictionService:
    """Coordinates prediction requests with the AI service."""

    def __init__(self, ai_client: AIClient):
        self.ai_client = ai_client

    def run_prediction(
        self,
        patient_data: dict[str, Any],
    ) -> dict[str, Any]:
        return self.ai_client.predict(patient_data)
