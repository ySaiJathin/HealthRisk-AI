from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.models.assessment import Assessment
from backend.app.models.care_plan import CarePlan
from backend.app.models.patient import Patient
from backend.app.models.prediction import Prediction
from backend.app.schemas.assessment import (
    AssessmentRequest,
    AssessmentResponse,
)
from backend.app.services.ai_client import AIClient
from backend.app.services.prediction_service import PredictionService


router = APIRouter(
    prefix="/api/v1/assessments",
    tags=["Assessments"],
)


def get_prediction_service() -> PredictionService:
    return PredictionService(
        AIClient()
    )


@router.post(
    "/",
    response_model=AssessmentResponse,
)
def create_assessment(
    assessment: AssessmentRequest,
    db: Session = Depends(get_db),
    prediction_service: PredictionService = Depends(
        get_prediction_service
    ),
) -> dict[str, Any]:

    # ---------------------------------------------------------
    # 1. Verify patient exists
    # ---------------------------------------------------------

    patient = db.get(
        Patient,
        assessment.patient_id,
    )

    if patient is None:
        raise HTTPException(
            status_code=404,
            detail="Patient not found",
        )

    # ---------------------------------------------------------
    # 2. Prepare AI input
    # ---------------------------------------------------------

    patient_data = {
        "diabetes": assessment.diabetes,
        "heart": assessment.heart,
        "readmission": assessment.readmission,
    }

    # ---------------------------------------------------------
    # 3. Call AI service
    # ---------------------------------------------------------

    try:
        ai_result = prediction_service.run_prediction(
            patient_data
        )

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    # ---------------------------------------------------------
    # 4. Validate AI response
    # ---------------------------------------------------------

    try:
        model_results = ai_result["prediction"]
        risk_result = ai_result["risk"]
        care_plan_result = ai_result["care_plan"]

    except KeyError as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Invalid AI service response. "
                f"Missing field: {exc.args[0]}"
            ),
        ) from exc

    # ---------------------------------------------------------
    # 5. Save assessment
    # ---------------------------------------------------------

    db_assessment = Assessment(
        patient_id=assessment.patient_id,
        health_data=patient_data,
    )

    db.add(db_assessment)
    db.flush()

    # ---------------------------------------------------------
    # 6. Save prediction
    # ---------------------------------------------------------

    try:
        prediction = Prediction(
            assessment_id=db_assessment.id,
            diabetes_probability=model_results["diabetes"][
                "probability"
            ],
            heart_probability=model_results["heart"][
                "probability"
            ],
            readmission_probability=model_results["readmission"][
                "probability"
            ],
            risk_score=risk_result["risk_score"],
            risk_category=risk_result["risk_category"],
        )

    except KeyError as exc:
        db.rollback()

        raise HTTPException(
            status_code=502,
            detail=(
                "Invalid prediction data from AI service. "
                f"Missing field: {exc.args[0]}"
            ),
        ) from exc

    db.add(prediction)
    db.flush()

    # ---------------------------------------------------------
    # 7. Save care plan
    # ---------------------------------------------------------

    care_plan = CarePlan(
        prediction_id=prediction.id,
        plan=care_plan_result,
    )

    db.add(care_plan)

    # ---------------------------------------------------------
    # 8. Commit transaction
    # ---------------------------------------------------------

    try:
        db.commit()

    except Exception as exc:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail="Failed to save assessment",
        ) from exc

    # ---------------------------------------------------------
    # 9. Return complete assessment
    # ---------------------------------------------------------

    return {
        "assessment_id": db_assessment.id,
        "patient_id": assessment.patient_id,
        "prediction": model_results,
        "risk": risk_result,
        "care_plan": care_plan_result,
    }
