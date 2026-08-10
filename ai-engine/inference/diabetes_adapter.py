from pathlib import Path

import pandas as pd
import xgboost as xgb


class DiabetesModel:
    """Inference wrapper for the trained diabetes XGBoost model."""

    FEATURES = [
        "HighBP",
        "HighChol",
        "CholCheck",
        "BMI",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "Fruits",
        "Veggies",
        "HvyAlcoholConsump",
        "AnyHealthcare",
        "NoDocbcCost",
        "GenHlth",
        "MentHlth",
        "PhysHlth",
        "DiffWalk",
        "Sex",
        "Age",
        "Education",
        "Income",
        "Lifestyle_Risk",
        "Cardiovascular_Risk",
        "Health_Burden",
        "Preventive_Care",
        "Overall_Health_Risk",
    ]

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Diabetes model not found: {self.model_path}"
            )

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(self.model_path))

    @staticmethod
    def engineer_features(data: dict) -> dict:
        """Reproduce the feature engineering used during training."""

        data = data.copy()

        data["Lifestyle_Risk"] = (
            data["Smoker"]
            + data["HvyAlcoholConsump"]
            + (1 - data["PhysActivity"])
        )

        data["Cardiovascular_Risk"] = (
            data["HighBP"]
            + data["HighChol"]
            + data["HeartDiseaseorAttack"]
            + data["Stroke"]
        )

        data["Health_Burden"] = (
            data["GenHlth"]
            + data["MentHlth"]
            + data["PhysHlth"]
            + data["DiffWalk"]
        )

        data["Preventive_Care"] = (
            data["CholCheck"]
            + data["AnyHealthcare"]
            + (1 - data["NoDocbcCost"])
        )

        data["Overall_Health_Risk"] = (
            data["Lifestyle_Risk"]
            + data["Cardiovascular_Risk"]
            + data["Health_Burden"]
        )

        return data

    def predict(self, patient_data: dict) -> dict:
        """Return diabetes probability and binary prediction."""

        data = self.engineer_features(patient_data)

        missing = [
            feature
            for feature in self.FEATURES
            if feature not in data
        ]

        if missing:
            raise ValueError(
                f"Missing diabetes features: {missing}"
            )

        df = pd.DataFrame(
            [[data[feature] for feature in self.FEATURES]],
            columns=self.FEATURES,
        )

        probability = float(
            self.model.predict_proba(df)[0, 1]
        )

        threshold = 0.65

        prediction = int(probability >= threshold)

        return {
            "probability": probability,
            "prediction": prediction,
            "threshold": threshold,
        }