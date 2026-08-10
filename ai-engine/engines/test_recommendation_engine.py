from recommendation_engine import generate_care_plan


# =========================================================
# High/Critical patient
# =========================================================

model_results = {
    "diabetes": {
        "probability": 0.8296928405761719,
        "prediction": 1,
        "threshold": 0.65,
    },

    "heart": {
        "probability": 1.0,
        "prediction": 1,
        "threshold": 0.5,
    },

    "readmission": {
        "probability": 0.8051753670050357,
        "prediction": 1,
        "threshold": 0.5,
    },
}


risk_result = {
    "risk_score": 82.13,
    "risk_category": "Critical",
}


care_plan = generate_care_plan(
    model_results,
    risk_result,
)


print("===== CARE PLAN =====")
print(care_plan)


# =========================================================
# Assertions
# =========================================================

assert care_plan["risk_score"] == 82.13

assert care_plan["risk_category"] == "Critical"

assert "Endocrinologist" in care_plan["specialists"]

assert "Cardiologist" in care_plan["specialists"]

assert "HbA1c" in care_plan["tests"]

assert "Lipid profile" in care_plan["tests"]

assert care_plan["follow_up"]["recommended"] is True

assert care_plan["follow_up"]["timeframe"] == "30 days"


print()
print("Recommendation Engine test passed.")