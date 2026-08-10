from pathlib import Path

import joblib
import pandas as pd


class ReadmissionModel:
    """Inference wrapper for the trained hospital readmission pipeline."""

    FEATURES = [
        "season",
        "age",
        "gender",
        "region",
        "primary_diagnosis",
        "comorbidities_count",
        "length_of_stay",
        "treatment_type",
        "medications_count",
        "followup_visits_last_year",
        "prev_readmissions",
        "insurance_type",
        "discharge_disposition",
        "readmission_risk_score",
        "Clinical_Burden",
        "Healthcare_Utilization",
        "Treatment_Complexity",
        "Medication_Intensity",
        "Elderly_High_Risk",
        "Frequent_Hospital_User",
        "High_Medication_Count",
        "Long_Stay",
    ]

    TREATMENT_COMPLEXITY = {
        "Conservative": 1,
        "Medical": 2,
        "Interventional": 3,
        "Surgical": 4,
    }

    # These are the min/max values used by the training
    # MinMaxScaler transformations.
    CLINICAL_MIN = {
        "age": 18,
        "comorbidities_count": 1,
        "medications_count": 2,
    }

    CLINICAL_MAX = {
        "age": 95,
        "comorbidities_count": 10,
        "medications_count": 18,
    }

    UTILIZATION_MIN = {
        "length_of_stay": 3,
        "prev_readmissions": 0,
        "followup_visits_last_year": 0,
    }

    UTILIZATION_MAX = {
        "length_of_stay": 15,
        "prev_readmissions": 5,
        "followup_visits_last_year": 10,
    }

    MEDICATION_MIN = {
        "medications_count": 2,
        "Treatment_Complexity": 1,
    }

    MEDICATION_MAX = {
        "medications_count": 18,
        "Treatment_Complexity": 4,
    }

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Readmission model not found: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

    @staticmethod
    def _minmax(
        value: float,
        minimum: float,
        maximum: float,
    ) -> float:
        """Apply the MinMaxScaler transformation."""

        if maximum == minimum:
            return 0.0

        return (value - minimum) / (maximum - minimum)

    def engineer_features(self, patient_data: dict) -> dict:
        """Reproduce readmission feature engineering from training."""

        data = patient_data.copy()

        # ---------------------------------------------------------
        # Treatment complexity
        # ---------------------------------------------------------

        treatment_type = data["treatment_type"]

        if treatment_type not in self.TREATMENT_COMPLEXITY:
            raise ValueError(
                f"Unknown treatment_type: {treatment_type}. "
                f"Expected one of: "
                f"{list(self.TREATMENT_COMPLEXITY.keys())}"
            )

        data["Treatment_Complexity"] = (
            self.TREATMENT_COMPLEXITY[treatment_type]
        )

        # ---------------------------------------------------------
        # Clinical Burden
        # ---------------------------------------------------------

        clinical_values = [
            self._minmax(
                data["age"],
                self.CLINICAL_MIN["age"],
                self.CLINICAL_MAX["age"],
            ),
            self._minmax(
                data["comorbidities_count"],
                self.CLINICAL_MIN["comorbidities_count"],
                self.CLINICAL_MAX["comorbidities_count"],
            ),
            self._minmax(
                data["medications_count"],
                self.CLINICAL_MIN["medications_count"],
                self.CLINICAL_MAX["medications_count"],
            ),
        ]

        data["Clinical_Burden"] = sum(clinical_values)

        # ---------------------------------------------------------
        # Healthcare Utilization
        # ---------------------------------------------------------

        utilization_values = [
            self._minmax(
                data["length_of_stay"],
                self.UTILIZATION_MIN["length_of_stay"],
                self.UTILIZATION_MAX["length_of_stay"],
            ),
            self._minmax(
                data["prev_readmissions"],
                self.UTILIZATION_MIN["prev_readmissions"],
                self.UTILIZATION_MAX["prev_readmissions"],
            ),
            self._minmax(
                data["followup_visits_last_year"],
                self.UTILIZATION_MIN["followup_visits_last_year"],
                self.UTILIZATION_MAX["followup_visits_last_year"],
            ),
        ]

        data["Healthcare_Utilization"] = sum(
            utilization_values
        )

        # ---------------------------------------------------------
        # Medication Intensity
        # ---------------------------------------------------------

        medication_values = [
            self._minmax(
                data["medications_count"],
                self.MEDICATION_MIN["medications_count"],
                self.MEDICATION_MAX["medications_count"],
            ),
            self._minmax(
                data["Treatment_Complexity"],
                self.MEDICATION_MIN["Treatment_Complexity"],
                self.MEDICATION_MAX["Treatment_Complexity"],
            ),
        ]

        data["Medication_Intensity"] = sum(
            medication_values
        )

        # ---------------------------------------------------------
        # Binary risk indicators
        # ---------------------------------------------------------

        data["Elderly_High_Risk"] = int(
            data["age"] >= 65
        )

        data["Frequent_Hospital_User"] = int(
            data["prev_readmissions"] >= 2
        )

        data["High_Medication_Count"] = int(
            data["medications_count"] >= 8
        )

        data["Long_Stay"] = int(
            data["length_of_stay"] >= 7
        )

        return data

    def predict(self, patient_data: dict) -> dict:
        """Return readmission probability and binary prediction."""

        data = self.engineer_features(patient_data)

        missing = [
            feature
            for feature in self.FEATURES
            if feature not in data
        ]

        if missing:
            raise ValueError(
                f"Missing readmission features: {missing}"
            )

        df = pd.DataFrame(
            [[data[feature] for feature in self.FEATURES]],
            columns=self.FEATURES,
        )

        probability = float(
            self.model.predict_proba(df)[0, 1]
        )

        prediction = int(probability >= 0.50)

        return {
            "probability": probability,
            "prediction": prediction,
            "threshold": 0.50,
        }