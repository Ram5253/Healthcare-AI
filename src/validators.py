import pandas as pd


VALID_RANGES = {
    "BMI":          (10.0, 100.0),
    "MentHlth":     (0, 30),
    "PhysHlth":     (0, 30),
    "GenHlth":      (1, 5),
    "Age":          (1, 13),
    "Education":    (1, 6),
    "Income":       (1, 8),
}

BINARY_FIELDS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
]


def validate_patient_input(data: dict) -> list[str]:
    """Return a list of validation error messages. Empty list means valid."""
    errors = []

    for field, (lo, hi) in VALID_RANGES.items():
        val = data.get(field)
        if val is None:
            errors.append(f"{field} is required.")
        elif not (lo <= val <= hi):
            errors.append(f"{field} must be between {lo} and {hi}, got {val}.")

    for field in BINARY_FIELDS:
        val = data.get(field)
        if val is None:
            errors.append(f"{field} is required.")
        elif val not in (0, 1):
            errors.append(f"{field} must be 0 or 1, got {val}.")

    return errors


def to_dataframe(data: dict) -> pd.DataFrame:
    """Convert validated patient dict to a single-row DataFrame."""
    ordered_cols = [
        "BMI", "MentHlth", "PhysHlth",
        "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
        "GenHlth", "Age", "Education", "Income",
    ]
    return pd.DataFrame([{col: data[col] for col in ordered_cols}])
