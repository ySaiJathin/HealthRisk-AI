import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(
    "ai-engine/datasets/processed/hospital_readmission_engineered.csv"
)

TARGET = "label"

DROP_COLUMNS = [
    "patient_id",
    "admission_date"
]

df = df.drop(columns=DROP_COLUMNS)

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop(columns=[TARGET])
y = df[TARGET]

# ==========================================
# COLUMN TYPES
# ==========================================

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    exclude=["object"]
).columns.tolist()

# ==========================================
# PREPROCESSOR
# ==========================================

categorical_transformer = Pipeline(
    steps=[
        ("imputer",
         SimpleImputer(strategy="most_frequent")),

        ("encoder",
         OneHotEncoder(
             handle_unknown="ignore"
         ))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ],
    remainder="passthrough"
)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# MODELS
# ==========================================

models = {
    "LogisticRegression":
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

    "RandomForest":
        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced"
        )
}

results = {}

best_auc = 0
best_pipeline = None

# ==========================================
# TRAINING LOOP
# ==========================================

for model_name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    probs = pipeline.predict_proba(X_test)[:,1]

    metrics = {

        "accuracy":
            accuracy_score(y_test, preds),

        "precision":
            precision_score(y_test, preds),

        "recall":
            recall_score(y_test, preds),

        "f1":
            f1_score(y_test, preds),

        "roc_auc":
            roc_auc_score(y_test, probs)
    }

    results[model_name] = metrics

    print(f"\n{model_name}")
    print(metrics)

    if metrics["roc_auc"] > best_auc:

        best_auc = metrics["roc_auc"]

        best_pipeline = pipeline

# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(
    best_pipeline,
    "ai-engine/saved_models/readmission.pkl"
)

# ==========================================
# SAVE METRICS
# ==========================================

with open(
    "ai-engine/evaluation/readmission_metrics.json",
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )

print("\nBest Model Saved")
print("ROC-AUC:", best_auc)