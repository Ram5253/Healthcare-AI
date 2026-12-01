import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validators import validate_patient_input, to_dataframe

VALID_PATIENT = {
    "BMI": 27.5, "MentHlth": 3, "PhysHlth": 2,
    "HighBP": 1, "HighChol": 0, "CholCheck": 1,
    "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
    "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
    "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
    "NoDocbcCost": 0, "DiffWalk": 0, "Sex": 1,
    "GenHlth": 2, "Age": 5, "Education": 4, "Income": 6,
}


def test_valid_patient_passes():
    assert validate_patient_input(VALID_PATIENT) == []


def test_bmi_out_of_range():
    bad = {**VALID_PATIENT, "BMI": 5.0}
    errors = validate_patient_input(bad)
    assert any("BMI" in e for e in errors)


def test_bmi_too_high():
    bad = {**VALID_PATIENT, "BMI": 200.0}
    errors = validate_patient_input(bad)
    assert any("BMI" in e for e in errors)


def test_binary_field_invalid_value():
    bad = {**VALID_PATIENT, "Smoker": 2}
    errors = validate_patient_input(bad)
    assert any("Smoker" in e for e in errors)


def test_missing_field():
    bad = {k: v for k, v in VALID_PATIENT.items() if k != "Age"}
    errors = validate_patient_input(bad)
    assert any("Age" in e for e in errors)


def test_gen_hlth_boundary():
    assert validate_patient_input({**VALID_PATIENT, "GenHlth": 1}) == []
    assert validate_patient_input({**VALID_PATIENT, "GenHlth": 5}) == []
    assert len(validate_patient_input({**VALID_PATIENT, "GenHlth": 6})) > 0


def test_to_dataframe_shape():
    df = to_dataframe(VALID_PATIENT)
    assert df.shape == (1, 21)


def test_to_dataframe_columns():
    df = to_dataframe(VALID_PATIENT)
    assert "BMI" in df.columns
    assert "Diabetes_binary" not in df.columns


def test_ment_hlth_boundary():
    assert validate_patient_input({**VALID_PATIENT, "MentHlth": 0}) == []
    assert validate_patient_input({**VALID_PATIENT, "MentHlth": 30}) == []
    assert len(validate_patient_input({**VALID_PATIENT, "MentHlth": 31})) > 0
