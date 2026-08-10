from typing import Any

from pydantic import BaseModel


class CarePlanResponse(BaseModel):
    risk_score: float
    risk_category: str
    specialists: list[str]
    tests: list[str]
    lifestyle: list[str]
    diet: list[str]
    monitoring: list[str]
    follow_up: dict[str, Any]
