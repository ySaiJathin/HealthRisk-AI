from typing import Any


def generate_care_plan(
    model_results: dict[str, Any],
    risk_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate a deterministic patient care plan from
    model predictions and the overall risk result.

    Parameters
    ----------
    model_results:
        Output from ModelService.predict_all().

    risk_result:
        Output from calculate_risk().

    Returns
    -------
    dict
        Patient care plan.
    """

    # ---------------------------------------------------------
    # Validate required model results
    # ---------------------------------------------------------

    required_models = [
        "diabetes",
        "heart",
        "readmission",
    ]

    for model_name in required_models:
        if model_name not in model_results:
            raise ValueError(
                f"Missing '{model_name}' model result"
            )

    if "risk_score" not in risk_result:
        raise ValueError(
            "Missing 'risk_score' in risk result"
        )

    if "risk_category" not in risk_result:
        raise ValueError(
            "Missing 'risk_category' in risk result"
        )

    # ---------------------------------------------------------
    # Extract probabilities
    # ---------------------------------------------------------

    diabetes_probability = model_results[
        "diabetes"
    ]["probability"]

    heart_probability = model_results[
        "heart"
    ]["probability"]

    readmission_probability = model_results[
        "readmission"
    ]["probability"]

    risk_score = risk_result["risk_score"]
    risk_category = risk_result["risk_category"]

    # ---------------------------------------------------------
    # Initialize care plan
    # ---------------------------------------------------------

    specialists: list[str] = []
    tests: list[str] = []
    lifestyle: list[str] = []
    diet: list[str] = []
    monitoring: list[str] = []

    # ---------------------------------------------------------
    # Diabetes recommendations
    # ---------------------------------------------------------

    if diabetes_probability >= 0.65:

        specialists.append("Endocrinologist")

        tests.extend([
            "HbA1c",
            "Blood glucose monitoring",
        ])

        diet.extend([
            "Reduce added sugar",
            "Follow a balanced diet",
        ])

        lifestyle.extend([
            "Regular physical activity",
            "Weight management",
        ])

        monitoring.append(
            "Monitor blood glucose regularly"
        )

    # ---------------------------------------------------------
    # Heart recommendations
    # ---------------------------------------------------------

    if heart_probability >= 0.50:

        specialists.append("Cardiologist")

        tests.extend([
            "Blood pressure assessment",
            "Lipid profile",
        ])

        diet.append(
            "Reduce saturated fat"
        )

        lifestyle.extend([
            "Heart-healthy physical activity",
            "Avoid smoking",
        ])

        monitoring.append(
            "Monitor blood pressure"
        )

    # ---------------------------------------------------------
    # Readmission recommendations
    # ---------------------------------------------------------

    if readmission_probability >= 0.50:

        tests.append(
            "Medication review"
        )

        monitoring.extend([
            "Monitor follow-up requirements",
            "Review medication adherence",
        ])

        lifestyle.append(
            "Maintain scheduled follow-up visits"
        )

    # ---------------------------------------------------------
    # Overall risk recommendations
    # ---------------------------------------------------------

    if risk_category in ["High", "Critical"]:

        lifestyle.append(
            "Maintain regular clinical follow-up"
        )

    if risk_category == "Critical":

        follow_up_recommended = True
        follow_up_timeframe = "30 days"

    elif risk_category == "High":

        follow_up_recommended = True
        follow_up_timeframe = "60 days"

    elif risk_category == "Moderate":

        follow_up_recommended = True
        follow_up_timeframe = "90 days"

    else:

        follow_up_recommended = False
        follow_up_timeframe = None

    # ---------------------------------------------------------
    # Remove duplicate recommendations
    # ---------------------------------------------------------

    specialists = list(dict.fromkeys(specialists))
    tests = list(dict.fromkeys(tests))
    lifestyle = list(dict.fromkeys(lifestyle))
    diet = list(dict.fromkeys(diet))
    monitoring = list(dict.fromkeys(monitoring))

    # ---------------------------------------------------------
    # Build Patient Care Plan
    # ---------------------------------------------------------

    return {
        "risk_score": risk_score,
        "risk_category": risk_category,

        "specialists": specialists,

        "tests": tests,

        "lifestyle": lifestyle,

        "diet": diet,

        "monitoring": monitoring,

        "follow_up": {
            "recommended": follow_up_recommended,
            "timeframe": follow_up_timeframe,
        },
    }
