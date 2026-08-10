
from typing import Any

import httpx


class AIClient:
    """Client for communicating with the local AI inference service."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001",
    ):
        self.base_url = base_url.rstrip("/")

    def predict(
        self,
        patient_data: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            response = httpx.post(
                f"{self.base_url}/predict",
                json=patient_data,
                timeout=60.0,
            )

            response.raise_for_status()

            return response.json()

        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"AI service request failed: {exc}"
            ) from exc
