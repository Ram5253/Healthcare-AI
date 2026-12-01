import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.recommendation_engine import get_recommendations

BASE = {
    "BMI": 22.0, "MentHlth": 2, "PhysHlth": 1,
    "HighBP": 0, "HighChol": 0, "CholCheck": 1,
    "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
    "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
    "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
    "NoDocbcCost": 0, "DiffWalk": 0, "Sex": 0,
    "GenHlth": 2, "Age": 4, "Education": 5, "Income": 6,
}


def test_returns_list():
    result = get_recommendations(BASE, 0.2)
    assert isinstance(result, list)
    assert len(result) > 0


def test_healthy_patient_gets_positive_message():
    tips = get_recommendations(BASE, 0.15)
    assert any("reasonable" in t.lower() or "keep" in t.lower() for t in tips)


def test_obese_bmi_triggers_tip():
    tips = get_recommendations({**BASE, "BMI": 35.0}, 0.6)
    assert any("bmi" in t.lower() or "weight" in t.lower() or "obesity" in t.lower() for t in tips)


def test_overweight_bmi_triggers_tip():
    tips = get_recommendations({**BASE, "BMI": 27.0}, 0.4)
    assert any("overweight" in t.lower() or "bmi" in t.lower() for t in tips)


def test_smoker_triggers_tip():
    tips = get_recommendations({**BASE, "Smoker": 1}, 0.5)
    assert any("smok" in t.lower() for t in tips)


def test_no_physical_activity_triggers_tip():
    tips = get_recommendations({**BASE, "PhysActivity": 0}, 0.4)
    assert any("exercise" in t.lower() or "physical" in t.lower() for t in tips)


def test_high_bp_triggers_tip():
    tips = get_recommendations({**BASE, "HighBP": 1}, 0.5)
    assert any("blood pressure" in t.lower() for t in tips)


def test_no_fruits_no_veggies_triggers_tip():
    tips = get_recommendations({**BASE, "Fruits": 0, "Veggies": 0}, 0.4)
    assert any("fruit" in t.lower() or "vegetable" in t.lower() for t in tips)


def test_poor_mental_health_triggers_tip():
    tips = get_recommendations({**BASE, "MentHlth": 20}, 0.5)
    assert any("mental" in t.lower() or "cortisol" in t.lower() for t in tips)


def test_heavy_alcohol_triggers_tip():
    tips = get_recommendations({**BASE, "HvyAlcoholConsump": 1}, 0.5)
    assert any("alcohol" in t.lower() for t in tips)
