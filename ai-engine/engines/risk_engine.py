def calculate_risk(
    diabetes_probability,
    heart_probability,
    readmission_probability,
    age,
    bmi,
    smoker=False,
    comorbidities=0
):
    """
    Calculate the patient's overall health risk.

    Model probabilities must be provided in the range [0, 1].

    Returns:
        {
            "risk_score": float,
            "risk_category": str
        }
    """

    # ---------------------------------------------------------
    # Validate model probabilities
    # ---------------------------------------------------------

    probabilities = {
        "diabetes_probability": diabetes_probability,
        "heart_probability": heart_probability,
        "readmission_probability": readmission_probability,
    }

    for name, probability in probabilities.items():
        if not 0 <= probability <= 1:
            raise ValueError(
                f"{name} must be between 0 and 1. "
                f"Received: {probability}"
            )

    # ---------------------------------------------------------
    # Clinical risk score
    # ---------------------------------------------------------

    clinical_score = 0

    if age >= 60:
        clinical_score += 10

    if bmi >= 30:
        clinical_score += 10

    if smoker:
        clinical_score += 10

    clinical_score += min(comorbidities * 2, 10)

    # Maximum clinical score = 40.
    #
    # Convert it to a 0-100 scale so it can be combined
    # meaningfully with model probabilities.
    clinical_score_normalized = (
        clinical_score / 40
    ) * 100

    # ---------------------------------------------------------
    # Model risk score
    # ---------------------------------------------------------

    # Model contribution = 90%
    #
    # Diabetes = 35%
    # Heart = 35%
    # Readmission = 20%

    model_score = (
        (diabetes_probability * 100 * 0.35)
        + (heart_probability * 100 * 0.35)
        + (readmission_probability * 100 * 0.20)
    )

    # ---------------------------------------------------------
    # Final overall risk
    # ---------------------------------------------------------

    # Clinical contribution = 10%

    risk_score = (
        model_score * 0.90
        + clinical_score_normalized * 0.10
    )

    risk_score = min(max(risk_score, 0), 100)

    # ---------------------------------------------------------
    # Risk category
    # ---------------------------------------------------------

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
        "risk_category": category,
    }