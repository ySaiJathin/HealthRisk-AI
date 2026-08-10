from risk_engine import calculate_risk


def test_high_risk_patient():
    result = calculate_risk(
        diabetes_probability=0.8296928405761719,
        heart_probability=1.0,
        readmission_probability=0.8051753670050357,
        age=72,
        bmi=31,
        smoker=True,
        comorbidities=5,
    )

    print("\nHigh-risk patient:")
    print(result)

    assert 0 <= result["risk_score"] <= 100
    assert result["risk_category"] == "Critical"


def test_low_risk_patient():
    result = calculate_risk(
        diabetes_probability=0.05,
        heart_probability=0.03,
        readmission_probability=0.04,
        age=30,
        bmi=22,
        smoker=False,
        comorbidities=0,
    )

    print("\nLow-risk patient:")
    print(result)

    assert 0 <= result["risk_score"] <= 100
    assert result["risk_category"] == "Low"


def test_invalid_probability():
    try:
        calculate_risk(
            diabetes_probability=82,
            heart_probability=0.5,
            readmission_probability=0.5,
            age=50,
            bmi=25,
        )

        raise AssertionError(
            "Expected ValueError for invalid probability"
        )

    except ValueError:
        pass


if __name__ == "__main__":
    test_high_risk_patient()
    test_low_risk_patient()
    test_invalid_probability()

    print("\nAll risk engine tests passed.")