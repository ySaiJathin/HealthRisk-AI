def calculate_risk(
    diabetes_probability,
    heart_probability,
    readmission_probability,
    age,
    bmi,
    smoker=False,
    comorbidities=0
):

    clinical_score = 0

    if age >= 60:
        clinical_score += 10

    if bmi >= 30:
        clinical_score += 10

    if smoker:
        clinical_score += 10

    clinical_score += min(comorbidities * 2, 10)

    risk_score = (
        (diabetes_probability * 0.35)
        + (heart_probability * 0.35)
        + (readmission_probability * 0.20)
        + clinical_score
    )

    risk_score = min(risk_score, 100)

    if risk_score >= 80:
        category = "Critical"
    elif risk_score >= 60:
        category = "High"
    elif risk_score >= 40:
        category = "Moderate"
    else:
        category = "Low"

    return {
        "risk_score": round(risk_score, 2),
        "risk_category": category
    }