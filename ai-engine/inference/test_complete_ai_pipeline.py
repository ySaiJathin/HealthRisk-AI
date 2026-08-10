import sys
from pathlib import Path

AI_ENGINE_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(AI_ENGINE_ROOT / "inference"))
sys.path.insert(0, str(AI_ENGINE_ROOT / "engines"))

from model_service import ModelService
from risk_engine import calculate_risk
from recommendation_engine import generate_care_plan


# =========================================================
# Sample patient
# =========================================================

patient = {
    "diabetes": {
        "HighBP": 1,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 31,
        "Smoker": 1,
        "Stroke": 0,
        "HeartDiseaseorAttack": 1,
        "PhysActivity": 0,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 4,
        "MentHlth": 5,
        "PhysHlth": 10,
        "DiffWalk": 1,
        "Sex": 1,
        "Age": 9,
        "Education": 4,
        "Income": 5,
        "Lifestyle_Risk": 2,
        "Cardiovascular_Risk": 2,
        "Health_Burden": 3,
        "Preventive_Care": 1,
        "Overall_Health_Risk": 3,
    },

    "heart": {
        "Age": 62,
        "Symptom_Count": 6,
        "Medical_Burden": 4,
        "Lifestyle_Risk": 4,
        "Pain_Arms_Jaw_Back": 1,
        "Chest_Pain": 1,
        "Fatigue": 1,
        "Swelling": 0,
        "Cold_Sweats_Nausea": 1,
        "Dizziness": 0,
        "Shortness_of_Breath": 1,
        "Palpitations": 1,
        "High_BP": 1,
        "High_Cholesterol": 1,
        "Sedentary_Lifestyle": 1,
        "Chronic_Stress": 1,
        "Obesity": 1,
        "Family_History": 1,
        "Smoking": 1,
        "Diabetes": 1,
        "Gender": 1,
    },

    "readmission": {
        "season": "Winter",
        "age": 72,
        "gender": "Male",
        "region": "North",
        "primary_diagnosis": "Cardiac",
        "comorbidities_count": 5,
        "length_of_stay": 9,
        "treatment_type": "Medical",
        "medications_count": 10,
        "followup_visits_last_year": 4,
        "prev_readmissions": 2,
        "insurance_type": "Private",
        "discharge_disposition": "Home",
        "readmission_risk_score": 0.7,
    },
}


# =========================================================
# 1. Run all three ML models
# =========================================================

model_service = ModelService()

model_results = model_service.predict_all(patient)

print("\n===== MODEL RESULTS =====")
print(model_results)


# =========================================================
# 2. Calculate overall risk
# =========================================================

diabetes_probability = model_results[
    "diabetes"
]["probability"]

heart_probability = model_results[
    "heart"
]["probability"]

readmission_probability = model_results[
    "readmission"
]["probability"]


risk_result = calculate_risk(
    diabetes_probability=diabetes_probability,
    heart_probability=heart_probability,
    readmission_probability=readmission_probability,
    age=patient["readmission"]["age"],
    bmi=patient["diabetes"]["BMI"],
    smoker=bool(patient["diabetes"]["Smoker"]),
    comorbidities=patient["readmission"]["comorbidities_count"],
)


print("\n===== OVERALL RISK =====")
print(risk_result)


# =========================================================
# 3. Generate Patient Care Plan
# =========================================================

care_plan = generate_care_plan(
    model_results=model_results,
    risk_result=risk_result,
)


print("\n===== PATIENT CARE PLAN =====")
print(care_plan)


# =========================================================
# 4. Validate complete pipeline
# =========================================================

assert "diabetes" in model_results
assert "heart" in model_results
assert "readmission" in model_results

assert 0 <= diabetes_probability <= 1
assert 0 <= heart_probability <= 1
assert 0 <= readmission_probability <= 1

assert "risk_score" in risk_result
assert "risk_category" in risk_result

assert 0 <= risk_result["risk_score"] <= 100

assert "risk_category" in care_plan
assert "specialists" in care_plan
assert "tests" in care_plan
assert "lifestyle" in care_plan
assert "diet" in care_plan
assert "monitoring" in care_plan
assert "follow_up" in care_plan

assert (
    care_plan["risk_category"]
    == risk_result["risk_category"]
)


print("\n========================================")
print("FULL AI CARE PIPELINE TEST PASSED")
print("========================================")