import json
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


def train_heart():

    print("=" * 60)
    print("Heart Disease Model Training Started")
    print("=" * 60)

    # -----------------------------
    # Load Dataset
    # -----------------------------
    df = pd.read_csv(
        "ai-engine/datasets/processed/heart_disease_selected_features.csv"
    )

    print(f"\nDataset Shape: {df.shape}")

    # -----------------------------
    # Features & Target
    # -----------------------------
    X = df.drop("Heart_Risk", axis=1)
    y = df["Heart_Risk"]

    # -----------------------------
    # Train Test Split
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")

    # -----------------------------
    # Hyperparameter Grid
    # -----------------------------
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    print("\nRunning GridSearchCV...")

    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    # -----------------------------
    # Best Model
    # -----------------------------
    model = grid_search.best_estimator_

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    # -----------------------------
    # Prediction
    # -----------------------------
    y_pred = model.predict(X_test)

    # -----------------------------
    # Metrics
    # -----------------------------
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
        "best_parameters": grid_search.best_params_
    }

    print("\n" + "=" * 60)
    print("Heart Disease Model Results")
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {roc_auc:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    # -----------------------------
    # Create Directories
    # -----------------------------
    os.makedirs("ai-engine/models", exist_ok=True)
    os.makedirs("ai-engine/metrics", exist_ok=True)

    # -----------------------------
    # Save Model
    # -----------------------------
    joblib.dump(
        model,
        "ai-engine/models/heart.pkl"
    )

    # -----------------------------
    # Save Metrics
    # -----------------------------
    with open(
        "ai-engine/metrics/heart_metrics.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=4)

    # -----------------------------
    # Save Feature List
    # -----------------------------
    with open(
        "ai-engine/metrics/heart_features.json",
        "w"
    ) as f:
        json.dump(list(X.columns), f, indent=4)

    print("\nModel saved successfully.")
    print("Location : ai-engine/models/heart.pkl")

    print("\nMetrics saved.")
    print("Location : ai-engine/metrics/heart_metrics.json")

    print("\nFeature list saved.")
    print("Location : ai-engine/metrics/heart_features.json")

    print("\nHeart Disease Training Completed Successfully")


if __name__ == "__main__":
    train_heart()