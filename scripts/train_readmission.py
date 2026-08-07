import json
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def train_readmission():

    print("=" * 60)
    print("Hospital Readmission Model Training Started")
    print("=" * 60)

    # --------------------------
    # Load Dataset
    # --------------------------

    df = pd.read_csv(
        "ai-engine/datasets/processed/hospital_readmission_engineered.csv"
    )

    print("Dataset Shape:", df.shape)

    # --------------------------
    # Drop unnecessary columns
    # --------------------------

    df = df.drop(
        columns=[
            "patient_id",
            "admission_date"
        ]
    )

    # --------------------------
    # Features & Target
    # --------------------------

    X = df.drop("label", axis=1)
    y = df["label"]

    # --------------------------
    # Categorical & Numeric Columns
    # --------------------------

    categorical_cols = [
        "season",
        "gender",
        "region",
        "primary_diagnosis",
        "treatment_type",
        "insurance_type",
        "discharge_disposition"
    ]

    numeric_cols = [
        col for col in X.columns
        if col not in categorical_cols
    ]

    # --------------------------
    # Preprocessing
    # --------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            ),
            (
                "num",
                "passthrough",
                numeric_cols
            )
        ]
    )

    # --------------------------
    # Pipeline
    # --------------------------

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42))
    ])

    # --------------------------
    # Train/Test Split
    # --------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # --------------------------
    # Hyperparameter Tuning
    # --------------------------

    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [10, 20, None],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2]
    }

    print("\nRunning GridSearchCV...")

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    model = grid.best_estimator_

    print("\nBest Parameters")
    print(grid.best_params_)

    # --------------------------
    # Prediction
    # --------------------------

    y_pred = model.predict(X_test)

    # --------------------------
    # Metrics
    # --------------------------

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "best_parameters": grid.best_params_
    }

    print("\nAccuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)
    print("ROC AUC  :", roc_auc)

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    # --------------------------
    # Save Outputs
    # --------------------------

    os.makedirs("ai-engine/models", exist_ok=True)
    os.makedirs("ai-engine/metrics", exist_ok=True)

    joblib.dump(
        model,
        "ai-engine/models/readmission.pkl"
    )

    with open(
        "ai-engine/metrics/readmission_metrics.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=4)

    with open(
        "ai-engine/metrics/readmission_features.json",
        "w"
    ) as f:
        json.dump(list(X.columns), f, indent=4)

    print("\nModel Saved Successfully")


if __name__ == "__main__":
    train_readmission()