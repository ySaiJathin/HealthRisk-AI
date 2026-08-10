from model_service import ModelService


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
    },

    "heart": {
        "Age": 62,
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


service = ModelService()

result = service.predict_all(patient)


print("\n===== UNIFIED MODEL SERVICE =====")
print(result)