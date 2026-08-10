from pathlib import Path

from diabetes_adapter import DiabetesModel
from heart_adapter import HeartModel
from readmission_adapter import ReadmissionModel


class ModelService:
    """
    Unified inference service for the three healthcare risk models.

    This class provides a single interface for the backend.
    """

    def __init__(self):
        # Resolve the ai-engine directory.
        #
        # model_service.py
        #     -> inference/
        #         -> ai-engine/
        self.ai_engine_root = Path(__file__).resolve().parents[1]

        diabetes_path = (
            self.ai_engine_root
            / "saved_models"
            / "diabetes"
            / "diabetes_xgboost.json"
        )

        heart_path = (
            self.ai_engine_root
            / "models"
            / "heart.pkl"
        )

        readmission_path = (
            self.ai_engine_root
            / "models"
            / "readmission.pkl"
        )

        self.diabetes_model = DiabetesModel(
            diabetes_path
        )

        self.heart_model = HeartModel(
            heart_path
        )

        self.readmission_model = ReadmissionModel(
            readmission_path
        )

    def predict_diabetes(
        self,
        patient_data: dict,
    ) -> dict:
        """Run the diabetes prediction."""

        return self.diabetes_model.predict(
            patient_data
        )

    def predict_heart(
        self,
        patient_data: dict,
    ) -> dict:
        """Run the heart-risk prediction."""

        return self.heart_model.predict(
            patient_data
        )

    def predict_readmission(
        self,
        patient_data: dict,
    ) -> dict:
        """Run the hospital readmission prediction."""

        return self.readmission_model.predict(
            patient_data
        )

    def predict_all(
        self,
        patient_data: dict,
    ) -> dict:
        """
        Run all three healthcare risk models.

        Expected input structure:

        {
            "diabetes": {...},
            "heart": {...},
            "readmission": {...}
        }
        """

        if "diabetes" not in patient_data:
            raise ValueError(
                "Missing 'diabetes' patient data"
            )

        if "heart" not in patient_data:
            raise ValueError(
                "Missing 'heart' patient data"
            )

        if "readmission" not in patient_data:
            raise ValueError(
                "Missing 'readmission' patient data"
            )

        diabetes_result = self.predict_diabetes(
            patient_data["diabetes"]
        )

        heart_result = self.predict_heart(
            patient_data["heart"]
        )

        readmission_result = self.predict_readmission(
            patient_data["readmission"]
        )

        return {
            "diabetes": diabetes_result,
            "heart": heart_result,
            "readmission": readmission_result,
        }