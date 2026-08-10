from pathlib import Path

import joblib
import pandas as pd


class HeartModel:
    """Inference wrapper for the trained heart-risk Random Forest model."""

    FEATURES = [
        "Age",
        "Symptom_Count",
        "Medical_Burden",
        "Lifestyle_Risk",
        "Pain_Arms_Jaw_Back",
        "Chest_Pain",
        "Fatigue",
        "Swelling",
        "Cold_Sweats_Nausea",
        "Dizziness",
        "Shortness_of_Breath",
        "Palpitations",
        "High_BP",
        "High_Cholesterol",
        "Sedentary_Lifestyle",
        "Chronic_Stress",
        "Obesity",
        "Family_History",
        "Smoking",
        "Diabetes",
        "Gender",
    ]

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Heart model not found: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

    @staticmethod
    def engineer_features(data: dict) -> dict:
        """Reproduce the feature engineering used during training."""

        data = data.copy()

        symptom_cols = [
            "Chest_Pain",
            "Shortness_of_Breath",
            "Fatigue",
            "Palpitations",
            "Dizziness",
            "Swelling",
            "Pain_Arms_Jaw_Back",
            "Cold_Sweats_Nausea",
        ]

        lifestyle_cols = [
            "Smoking",
            "Obesity",
            "Sedentary_Lifestyle",
            "Chronic_Stress",
        ]

        medical_cols = [
            "High_BP",
            "High_Cholesterol",
            "Diabetes",
            "Family_History",
        ]

        data["Symptom_Count"] = sum(
            data[column] for column in symptom_cols
        )

        data["Lifestyle_Risk"] = sum(
            data[column] for column in lifestyle_cols
        )

        data["Medical_Burden"] = sum(
            data[column] for column in medical_cols
        )

        return data

    def predict(self, patient_data: dict) -> dict:
        """Return heart-risk probability and binary prediction."""

        data = self.engineer_features(patient_data)

        missing = [
            feature
            for feature in self.FEATURES
            if feature not in data
        ]

        if missing:
            raise ValueError(
                f"Missing heart features: {missing}"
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