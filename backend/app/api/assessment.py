from fastapi import APIRouter

from backend.app.schemas.assessment import AssessmentRequest

router = APIRouter(
    prefix="/api/v1/assessments",
    tags=["Assessments"],
)


@router.post("/")
def create_assessment(
    assessment: AssessmentRequest,
):
    return {
        "message": "Assessment received",
        "patient_id": assessment.patient_id,
    }