from risk_engine import calculate_risk

result = calculate_risk(
    diabetes_probability=82,
    heart_probability=71,
    readmission_probability=64,
    age=65,
    bmi=31,
    smoker=True,
    comorbidities=3
)

print(result)